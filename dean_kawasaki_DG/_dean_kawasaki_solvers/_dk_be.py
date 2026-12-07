"""Backward Euler--Maruyama Dean--Kawasaki solvers (CG and primal DG)."""

import numpy as np
from firedrake import *
from firedrake.petsc import PETSc

from dean_kawasaki_DG._forms import cg_diffusion_form, discrete_gradient_form
from dean_kawasaki_DG._noise import DeanKawasakiNoise
from dean_kawasaki_DG._solver_base import SolverBase


def _as_tuple(args):
    if isinstance(args, (tuple, list)):
        return tuple(args)
    return (args,)


class _DKBE(SolverBase):
    """Backward Euler drift, explicit Euler--Maruyama noise.

    CG: usual continuous Galerkin stiffness matrix.
    DG: primal discrete-gradient stiffness matrix B.T H^{-1} B.

    Both use element-local DG(p+1) noise factorisation and PETSc-only
    timesteps, on periodic meshes.
    """

    family = None

    def __init__(
        self,
        mesh,
        degree: int,
        dt: float,
        args: tuple,
        variant: str = "equispaced",
        SEED: int | None = None,
        *,
        quadrature_degree: int | None = None,
        solver_parameters=None,
    ):
        super().__init__(mesh, degree, dt, args, variant)
        parsed = _as_tuple(args)
        if len(parsed) != 2:
            raise ValueError("args must be (kappa, num_particles); no penalty parameter")
        self._kappa = float(parsed[0])
        self._num_particles = int(parsed[1])
        if self._kappa <= 0 or self._num_particles <= 0 or dt <= 0:
            raise ValueError("kappa, dt and num_particles must be positive")
        if degree < 1 or self.family not in ("CG", "DG"):
            raise ValueError("Use degree >= 1 and family='CG' or 'DG'")

        self._V_rho = FunctionSpace(mesh, self.family, degree, variant=variant)
        self._rho0 = Function(self._V_rho, name="rho")
        self.solution = self._rho0

        coords = SpatialCoordinate(mesh)
        self.coordinates = coords
        if len(coords) > 0:
            self.x = coords[0]
        if len(coords) > 1:
            self.y = coords[1]

        noise_degree = (
            degree - 1 if self.family == "CG"
            else degree + 1
        )

        self.noise = DeanKawasakiNoise(
            mesh=mesh,
            density_space=self._V_rho,
            degree=degree,
            noise_degree=noise_degree,
            dt=dt,
            kappa=self._kappa,
            num_particles=self._num_particles,
            variant=variant,
            seed=SEED,
            quadrature_degree=quadrature_degree,
        )
        W = self.noise.space  # vector DG(p+1)
        u = TrialFunction(self._V_rho)
        v = TestFunction(self._V_rho)
        z = TrialFunction(W)
        tau = TestFunction(W)

        # Scalar mass matrix and noise load map B: V -> W*.
        self._M_fd = assemble(inner(u, v) * dx, mat_type="aij")
        self._M = self._M_fd.petscmat

        if self.family == "CG":
            b_form = inner(grad(u), tau) * dx
        else:
            b_form = discrete_gradient_form(mesh, u, tau)
        self._B_fd = assemble(b_form, mat_type="aij")
        self._B = self._B_fd.petscmat

        # Deterministic stiffness matrix.
        if self.family == "CG":
            self._K_fd = assemble(cg_diffusion_form(u, v), mat_type="aij")
            K = self._K_fd.petscmat
        else:
            # H is the vector DG(p+1) mass matrix, block diagonal by cell.
            H_inv_fd = assemble(Tensor(inner(z, tau) * dx).inv, mat_type="aij")
            HinvB = H_inv_fd.petscmat.matMult(self._B)
            K = self._B.transposeMatMult(HinvB)
            HinvB.destroy()

        # Time-independent backward Euler matrix.
        self._A = self._M.copy()
        self._A.axpy(
            self._kappa * self._dt,
            K,
            structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN,
        )
        self._A.assemble()
        if self.family == "DG":
            K.destroy()

        # Reused factorisation / preconditioner.
        params = {} if solver_parameters is None else dict(solver_parameters)
        if params.pop("mat_type", "aij") != "aij":
            raise ValueError("Only mat_type='aij' is supported")
        allowed = {
            "ksp_type", "pc_type", "ksp_rtol", "ksp_atol", "ksp_max_it",
            "pc_factor_mat_solver_type",
        }
        unknown = set(params) - allowed
        if unknown:
            raise ValueError(f"Unsupported solver_parameters: {sorted(unknown)}")

        self._ksp = PETSc.KSP().create(comm=mesh.comm)
        self._ksp.setOperators(self._A)
        self._ksp.setType(params.get("ksp_type", "preonly"))
        pc = self._ksp.getPC()
        pc.setType(params.get("pc_type", "lu"))
        if "pc_factor_mat_solver_type" in params:
            pc.setFactorSolverType(params["pc_factor_mat_solver_type"])
        tolerances = {}
        for key, name in (("ksp_rtol", "rtol"), ("ksp_atol", "atol"),
                          ("ksp_max_it", "max_it")):
            if key in params:
                tolerances[name] = params[key]
        if tolerances:
            self._ksp.setTolerances(**tolerances)
        self._ksp.setUp()

        self._rhs = self._M.createVecLeft()
        self._noise_rhs = self._M.createVecLeft()

    def project_initial_condition(self):
        if self.initial_condition is None:
            raise ValueError("You have not provided an initial condition")
        self._rho0.project(self.initial_condition)

    def _step(self):
        # The unclipped density is passed to the PyOP2 sampler, which
        # evaluates max(rho_h(x_q), 0) at quadrature points.
        with PETSc.Log.Event("DK noise sample"):
            self.noise.sample(self._rho0)

        with PETSc.Log.Event("DK PETSc backward Euler"):
            with self._rho0.dat.vec as u_vec:
                self._M.mult(u_vec, self._rhs)
                with self.noise.field.dat.vec_ro as z_vec:
                    self._B.multTranspose(z_vec, self._noise_rhs)
                self._rhs.axpy(self.noise.coefficient, self._noise_rhs)
                self._ksp.solve(self._rhs, u_vec)

    def _solve(self, t_final: float, save_steps: None | np.ndarray):
        self.project_initial_condition()
        num_steps = self.get_numsteps(t_final)
        if not np.isclose(num_steps * self._dt, t_final, rtol=0, atol=1e-10):
            raise ValueError("t_final must be an integer multiple of dt")
        save_set = None if save_steps is None else set(map(int, save_steps))
        saved = []
        if save_set is not None and 0 in save_set:
            saved.append(self._rho0.copy(deepcopy=True))
        for step in range(1, num_steps + 1):
            self._step()
            if save_set is not None and step in save_set:
                saved.append(self._rho0.copy(deepcopy=True))
        return saved if save_set is not None else self._rho0


class DK_CG_BE(_DKBE):
    """CG(p) Dean--Kawasaki with DG(p+1) element-local noise."""
    family = "CG"


class DK_DG_BE(_DKBE):
    """Primal penalty-free DG(p) with DG(p+1) discrete gradient and noise."""
    family = "DG"


DK_CG_BE_1D = DK_CG_BE
DK_CG_BE_2D = DK_CG_BE
DK_DG_BE_1D = DK_DG_BE
DK_DG_BE_2D = DK_DG_BE
