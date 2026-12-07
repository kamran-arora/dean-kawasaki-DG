from firedrake import *
from firedrake.petsc import PETSc

from dean_kawasaki_DG._forms import (
    cg_diffusion_form,
    discrete_gradient_form,
)
from dean_kawasaki_DG._solver_base import SolverBase

import numpy as np


def _as_tuple(args):
    if isinstance(args, tuple):
        return args
    if isinstance(args, list):
        return tuple(args)
    return (args,)


class _HeatBE(SolverBase):
    """
    Backward Euler heat equation solver.

    CG:
        Standard conforming Galerkin discretisation.

    DG:
        Penalty-free primal discrete-gradient discretisation,
        using the higher-order DG(p+1) gradient space.

    Both methods solve

        du/dt = kappa * Delta(u).

    The DG method uses

        K = B.T @ H^{-1} @ B,

    where H is the vector DG(p+1) mass matrix.
    """

    family = None

    def __init__(
        self,
        mesh,
        degree: int,
        dt: float,
        args: tuple,
        variant: str = "equispaced",
        solver_parameters=None,
    ):
        super().__init__(mesh, degree, dt, args, variant)

        parsed = _as_tuple(args)

        if len(parsed) != 1:
            raise ValueError("args must contain only kappa")
        self._kappa = float(parsed[0])
        if self._kappa < 0:
            raise ValueError("kappa must be nonnegative")
        if self._dt <= 0:
            raise ValueError("dt must be positive")
        if self._degree < 1:
            raise ValueError("degree must be >= 1")
        if self.family not in {"CG", "DG"}:
            raise ValueError("Unknown finite element family")
        # --------------------------------------------------
        # Density space
        # --------------------------------------------------

        self._V = FunctionSpace(
            mesh,
            self.family,
            degree,
            variant=variant,
        )

        self._u0 = Function(self._V, name="heat")
        self.solution = self._u0

        # --------------------------------------------------
        # Coordinate access
        # --------------------------------------------------

        coords = SpatialCoordinate(mesh)
        self.coordinates = coords
        if len(coords) >= 1:
            self.x = coords[0]
        if len(coords) >= 2:
            self.y = coords[1]

        # --------------------------------------------------
        # Construct solver
        # --------------------------------------------------

        if self.family == "CG":
            self._setup_cg(solver_parameters)
        else:
            self._setup_dg(solver_parameters)

    def _setup_cg(self, solver_parameters):
        """
        Standard CG backward Euler formulation.
        """

        u = TrialFunction(self._V)
        v = TestFunction(self._V)

        self._u_tmp = Function(self._V, name="heat_tmp")

        a = (inner(u, v) * dx
            + self._dt * self._kappa
            * cg_diffusion_form(u, v)
        )

        L = inner(self._u0, v) * dx

        params = solver_parameters or {
            "mat_type": "aij",
            "ksp_type": "preonly",
            "pc_type": "lu",
        }

        problem = LinearVariationalProblem(
            a,
            L,
            self._u_tmp,
            constant_jacobian=True,
        )

        self._solver = LinearVariationalSolver(
            problem,
            solver_parameters=params,
        )

    def _setup_dg(self, solver_parameters):
        """
        Primal DG(p+1) discrete-gradient method.

        Constructs the backward Euler matrix

            A = M + kappa*dt*B.T @ H^{-1} @ B.

        H^{-1} is assembled elementwise using Slate.

        The resulting PETSc matrix and solver are reused
        for every timestep.
        """

        # --------------------------------------------------
        # 1. Higher-order discrete-gradient space
        # --------------------------------------------------

        self._W = VectorFunctionSpace(
            self._mesh,
            "DG",
            self._degree + 1,
            variant=self._variant,
        )

        u = TrialFunction(self._V)
        v = TestFunction(self._V)

        q = TrialFunction(self._W)
        tau = TestFunction(self._W)

        # --------------------------------------------------
        # 2. Scalar DG mass matrix M
        # --------------------------------------------------

        self._M_fd = assemble(
            inner(u, v) * dx,
            mat_type="aij",
        )

        self._M = self._M_fd.petscmat

        # --------------------------------------------------
        # 3. Discrete-gradient matrix B
        # --------------------------------------------------

        b_form = discrete_gradient_form(
            self._mesh,
            u,
            tau,
        )

        self._B_fd = assemble(
            b_form,
            mat_type="aij",
        )

        self._B = self._B_fd.petscmat

        # --------------------------------------------------
        # 4. Inverse vector DG mass matrix H^{-1}
        # --------------------------------------------------

        H_form = inner(q, tau) * dx

        H_inv_fd = assemble(
            Tensor(H_form).inv,
            mat_type="aij",
        )

        H_inv = H_inv_fd.petscmat

        # --------------------------------------------------
        # 5. Primal stiffness matrix K = B^T H^{-1} B
        # --------------------------------------------------

        HinvB = H_inv.matMult(self._B)

        K = self._B.transposeMatMult(HinvB)

        # --------------------------------------------------
        # 6. Backward Euler matrix
        # --------------------------------------------------

        self._A = self._M.copy()

        self._A.axpy(
            self._dt * self._kappa,
            K,
            structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN,
        )

        self._A.assemble()

        # Free temporary matrix products.
        HinvB.destroy()
        K.destroy()

        # --------------------------------------------------
        # 7. PETSc solver
        # --------------------------------------------------

        params = dict(solver_parameters or {})

        # The primal matrix is explicitly assembled as AIJ.
        if params.get("mat_type", "aij") != "aij":
            raise ValueError("DG primal solver requires mat_type='aij'")

        supported = {
            "mat_type",
            "ksp_type",
            "pc_type",
            "ksp_rtol",
            "ksp_atol",
            "ksp_max_it",
            "pc_factor_mat_solver_type",
        }

        unknown = set(params) - supported

        if unknown:
            raise ValueError(
                f"Unsupported PETSc solver parameters: {unknown}"
            )

        self._ksp = PETSc.KSP().create(
            comm=self._mesh.comm
        )

        self._ksp.setOperators(self._A)

        self._ksp.setType(
            params.get("ksp_type", "preonly")
        )

        pc = self._ksp.getPC()

        pc.setType(
            params.get("pc_type", "lu")
        )

        if "pc_factor_mat_solver_type" in params:
            pc.setFactorSolverType(
                params["pc_factor_mat_solver_type"]
            )

        tolerances = {}

        if "ksp_rtol" in params:
            tolerances["rtol"] = params["ksp_rtol"]

        if "ksp_atol" in params:
            tolerances["atol"] = params["ksp_atol"]

        if "ksp_max_it" in params:
            tolerances["max_it"] = params["ksp_max_it"]

        if tolerances:
            self._ksp.setTolerances(**tolerances)

        self._ksp.setUp()

        # --------------------------------------------------
        # 8. Reusable RHS
        # --------------------------------------------------

        self._rhs = self._M.createVecLeft()

    def project_initial_condition(self):
        """
        Initialise the solution.
        """

        if self.initial_condition is None:
            raise ValueError(
                "You have not provided an initial condition"
            )

        self._u0.project(self.initial_condition)

    def _step(self):
        """
        Perform one backward Euler step.
        """

        if self.family == "CG":

            self._solver.solve()

            self._u0.assign(self._u_tmp)

        else:

            # Primal DG timestep:
            #
            #   A U^{n+1} = M U^n
            #
            # No UFL assembly is required.

            with self._u0.dat.vec as u_vec:

                self._M.mult(
                    u_vec,
                    self._rhs,
                )

                self._ksp.solve(
                    self._rhs,
                    u_vec,
                )

    def _solve(
        self,
        t_final: float,
        save_steps: None | np.ndarray,
    ):
        """
        Solve the heat equation and optionally save snapshots.
        """

        self.project_initial_condition()

        num_steps = self.get_numsteps(t_final)

        if not np.isclose(
            num_steps * self._dt,
            t_final,
            rtol=0.0,
            atol=1.0e-10,
        ):
            raise ValueError(
                "t_final must be an integer multiple of dt"
            )

        saved = []

        save_set = (
            None if save_steps is None
            else set(int(step) for step in save_steps)
        )

        if save_set is not None and 0 in save_set:
            saved.append(
                self._u0.copy(deepcopy=True)
            )

        for step in range(1, num_steps + 1):

            self._step()

            if save_set is not None and step in save_set:
                saved.append(
                    self._u0.copy(deepcopy=True)
                )

        if save_set is not None:
            return saved

        return self._u0


class HEAT_CG_BE(_HeatBE):
    """
    Backward Euler heat solver using CG elements.
    """

    family = "CG"


class HEAT_DG_BE(_HeatBE):
    """
    Backward Euler heat solver using the penalty-free
    primal DG(p+1) discrete-gradient method.
    """

    family = "DG"


# 1D and 2D aliases

HEAT_CG_BE_1D = HEAT_CG_BE
HEAT_CG_BE_2D = HEAT_CG_BE

HEAT_DG_BE_1D = HEAT_DG_BE
HEAT_DG_BE_2D = HEAT_DG_BE