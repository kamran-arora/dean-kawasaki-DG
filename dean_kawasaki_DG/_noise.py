from __future__ import annotations

import numpy as np
from firedrake import (
    FacetNormal,
    FiniteElement,
    Function,
    FunctionSpace,
    JacobianDeterminant,
    TensorFunctionSpace,
    VectorFunctionSpace,
    avg,
    dS,
    dx,
    grad,
    inner,
    jump,
)
from firedrake.petsc import PETSc
from pyop2 import op2
from ufl.geometry import QuadratureWeight


class DeanKawasakiNoise:
    """
    Cell-local PyOP2 Dean--Kawasaki noise factorisation.

    Density space:
        CG(p) or DG(p)

    Noise space:
        Vector DG(noise_degree)

    Recommended choices:
        CG(p): noise_degree = p - 1
        DG(p): noise_degree = p + 1

    The weighted mass matrix is

        P_K[i,j] = integral_K max(rho_h(x), 0) phi_i(x) phi_j(x) dx.

    The sampled noise field has coefficients

        Z = H^{-1} R(rho_h^+) xi,

    where

        R R^T = P(rho_h^+),
        xi ~ N(0, I).

    The stochastic load is

        sqrt(2*kappa*dt/N) * B.T @ Z.
    """

    def __init__(
        self,
        mesh,
        density_space,
        degree: int,
        noise_degree: int,
        dt: float,
        kappa: float,
        num_particles: int,
        variant: str = "equispaced",
        *,
        seed: int | None = None,
        quadrature_degree: int | None = None,
    ):
        if degree < 1:
            raise ValueError("degree must be >= 1")
        if dt <= 0 or kappa <= 0 or num_particles <= 0:
            raise ValueError("dt, kappa and num_particles must be positive")
        self.mesh = mesh
        self.density_space = density_space
        self.degree = degree
        self.noise_degree = noise_degree
        self.variant = variant
        self.coefficient = np.sqrt(2.0 * kappa * dt / num_particles)
        self.quadrature_degree = (
            max(4 * degree + 8, 12)
            if quadrature_degree is None
            else quadrature_degree
        )
        if self.quadrature_degree < 1:
            raise ValueError("quadrature_degree must be positive")
        self.rng = self._make_rng(mesh.comm, seed)
        self.space = VectorFunctionSpace(
            mesh, "DG", self.noise_degree, variant=variant
        )
        self.field = Function(self.space, name="dk_noise")
        self._setup_cell_factor_sampler()

    @staticmethod
    def _make_rng(comm, seed):
        if comm.size == 1:
            return np.random.default_rng(seed)
        if seed is None:
            entropy = np.random.SeedSequence().entropy if comm.rank == 0 else None
            seed = comm.bcast(entropy, root=0)
        streams = np.random.SeedSequence(seed).spawn(comm.size)
        return np.random.default_rng(streams[comm.rank])

    def _setup_cell_factor_sampler(self):
        """
        Set up the elementwise DG(noise_degree) weighted-mass factorisation.
        """
        self._rho_weight = Function(self.density_space)
        self._unit_noise = Function(self.space)
        if np.issubdtype(np.dtype(PETSc.ScalarType), np.complexfloating):
            raise NotImplementedError(
                "The cell-local Dean-Kawasaki noise sampler requires "
                "a real-valued PETSc build"
            )
        scalar_noise_space = FunctionSpace(
            self.mesh, "DG", self.noise_degree, variant=self.variant
        )
        quadrature_element = FiniteElement(
            "Quadrature",
            self.mesh.ufl_cell(),
            degree=self.quadrature_degree,
            quad_scheme="default",
        )
        quadrature_space = FunctionSpace(self.mesh, quadrature_element)
        self._physical_quadrature_weights = Function(
            quadrature_space, name="physical_quadrature_weights"
        )
        self._physical_quadrature_weights.interpolate(
            QuadratureWeight(self.mesh) * abs(JacobianDeterminant(self.mesh))
        )
        quadrature_fiat = quadrature_space.finat_element.fiat_equivalent
        quadrature_points = np.asarray(quadrature_fiat._points)
        zero_derivative = (0,) * self.mesh.topological_dimension()
        noise_basis = np.asarray(
            scalar_noise_space.finat_element.fiat_equivalent.tabulate(
                0, quadrature_points
            )[zero_derivative],
            dtype=PETSc.ScalarType,
        )
        density_basis = np.asarray(
            self.density_space.finat_element.fiat_equivalent.tabulate(
                0, quadrature_points
            )[zero_derivative],
            dtype=PETSc.ScalarType,
        )
        self._num_local_noise_dofs, num_quadrature_points = noise_basis.shape
        num_local_density_dofs, density_num_quadrature_points = density_basis.shape
        if density_num_quadrature_points != num_quadrature_points:
            raise RuntimeError("Density and noise basis quadrature tables do not match")
        geometric_dimension = self.mesh.geometric_dimension()
        self._noise_basis = op2.Global(
            noise_basis.size,
            np.ascontiguousarray(noise_basis).reshape(-1),
            PETSc.ScalarType,
            "dk_noise_basis",
            comm=self.mesh.comm,
        )
        self._density_basis = op2.Global(
            density_basis.size,
            np.ascontiguousarray(density_basis).reshape(-1),
            PETSc.ScalarType,
            "dk_density_basis",
            comm=self.mesh.comm,
        )
        mass_factor_space = TensorFunctionSpace(
            self.mesh,
            "DG",
            0,
            shape=(self._num_local_noise_dofs, self._num_local_noise_dofs),
        )
        self._mass_factor = Function(mass_factor_space, name="dk_local_mass_cholesky")
        mass_kernel = op2.Kernel(
            self._mass_factor_kernel_code(
                self._num_local_noise_dofs, num_quadrature_points
            ),
            "dk_mass_factor",
            requires_zeroed_output_arguments=False,
        )
        mass_loop = op2.ParLoop(
            mass_kernel,
            self.mesh.cell_set,
            self._mass_factor.dat(op2.WRITE, self._mass_factor.cell_node_map()),
            self._physical_quadrature_weights.dat(
                op2.READ, self._physical_quadrature_weights.cell_node_map()
            ),
            self._noise_basis(op2.READ),
        )
        with PETSc.Log.Event("dk p+1 setup local mass factors"):
            mass_loop()
        factor_kernel = op2.Kernel(
            self._factor_kernel_code(
                self._num_local_noise_dofs,
                num_local_density_dofs,
                num_quadrature_points,
                geometric_dimension,
            ),
            "dk_noise_factor",
            requires_zeroed_output_arguments=False,
        )
        self._factor_loop = op2.ParLoop(
            factor_kernel,
            self.mesh.cell_set,
            self.field.dat(op2.WRITE, self.field.cell_node_map()),
            self._rho_weight.dat(op2.READ, self._rho_weight.cell_node_map()),
            self._physical_quadrature_weights.dat(
                op2.READ, self._physical_quadrature_weights.cell_node_map()
            ),
            self._unit_noise.dat(op2.READ, self._unit_noise.cell_node_map()),
            self._mass_factor.dat(op2.READ, self._mass_factor.cell_node_map()),
            self._noise_basis(op2.READ),
            self._density_basis(op2.READ),
        )

    @staticmethod
    def _mass_factor_kernel_code(num_noise_dofs, num_quadrature_points):
        return f"""
#include <math.h>
void dk_mass_factor(
    PetscScalar *restrict factor,
    const PetscScalar *restrict weights,
    const PetscScalar *restrict basis)
{{
    const int n = {num_noise_dofs};
    const int nq = {num_quadrature_points};
    PetscScalar mass[{num_noise_dofs * num_noise_dofs}];
    for (int i = 0; i < n * n; ++i) {{
        mass[i] = 0.0;
        factor[i] = 0.0;
    }}
    for (int q = 0; q < nq; ++q)
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                mass[i*n + j] += weights[q]
                    * basis[i*nq + q] * basis[j*nq + q];
    /* Unpivoted Cholesky is safe here: this is the unweighted DG mass. */
    for (int k = 0; k < n; ++k) {{
        PetscScalar diagonal = mass[k*n + k];
        for (int j = 0; j < k; ++j)
            diagonal -= factor[k*n + j] * factor[k*n + j];
        factor[k*n + k] = sqrt(diagonal);
        for (int i = k + 1; i < n; ++i) {{
            PetscScalar entry = mass[i*n + k];
            for (int j = 0; j < k; ++j)
                entry -= factor[i*n + j] * factor[k*n + j];
            factor[i*n + k] = entry / factor[k*n + k];
        }}
    }}
}}
"""

    @staticmethod
    def _factor_kernel_code(
        num_noise_dofs,
        num_density_dofs,
        num_quadrature_points,
        geometric_dimension,
    ):
        real_epsilon = np.finfo(PETSc.RealType).eps
        return f"""
#include <math.h>
void dk_noise_factor(
    PetscScalar *restrict output,
    const PetscScalar *restrict density,
    const PetscScalar *restrict weights,
    const PetscScalar *restrict normal,
    const PetscScalar *restrict mass_factor,
    const PetscScalar *restrict noise_basis,
    const PetscScalar *restrict density_basis)
{{
    const int n = {num_noise_dofs};
    const int nrho = {num_density_dofs};
    const int nq = {num_quadrature_points};
    const int dimension = {geometric_dimension};
    PetscScalar matrix[{num_noise_dofs * num_noise_dofs}];
    PetscScalar factor[{num_noise_dofs * num_noise_dofs}];
    PetscScalar permuted[{num_noise_dofs * geometric_dimension}];
    PetscScalar rhs[{num_noise_dofs * geometric_dimension}];
    PetscScalar work[{num_noise_dofs}];
    int permutation[{num_noise_dofs}];
    for (int i = 0; i < n*n; ++i) {{
        matrix[i] = 0.0;
        factor[i] = 0.0;
    }}
    for (int i = 0; i < n; ++i)
        permutation[i] = i;
    /*
     * Assemble the scalar cell block
     * P_K = integral_K max(rho, 0) phi_i phi_j.
     * The same block applies independently to every vector component.
     */
    for (int q = 0; q < nq; ++q) {{
        PetscScalar positive_density = 0.0;
        for (int a = 0; a < nrho; ++a)
            positive_density += density[a] * density_basis[a*nq + q];
        positive_density = fmax(positive_density, 0.0);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                matrix[i*n + j] += weights[q] * positive_density
                    * noise_basis[i*nq + q] * noise_basis[j*nq + q];
    }}
    /*
     * Diagonally pivoted Cholesky for a positive-semidefinite matrix.
     * On exit P_K[permutation, permutation] = factor factor^T up to
     * roundoff-sized eigenvalues.
     */
    PetscScalar maximum_diagonal = 0.0;
    for (int i = 0; i < n; ++i)
        maximum_diagonal = fmax(
            maximum_diagonal, matrix[i*n + i]
        );
    const PetscScalar tolerance =
        {64.0 * real_epsilon:.17e} * n * maximum_diagonal;
    for (int k = 0; k < n; ++k) {{
        int pivot = k;
        for (int i = k + 1; i < n; ++i)
            if (matrix[i*n + i] > matrix[pivot*n + pivot])
                pivot = i;
        if (matrix[pivot*n + pivot] <= tolerance)
            break;
        if (pivot != k) {{
            for (int j = 0; j < n; ++j) {{
                PetscScalar temporary = matrix[k*n + j];
                matrix[k*n + j] = matrix[pivot*n + j];
                matrix[pivot*n + j] = temporary;
            }}
            for (int i = 0; i < n; ++i) {{
                PetscScalar temporary = matrix[i*n + k];
                matrix[i*n + k] = matrix[i*n + pivot];
                matrix[i*n + pivot] = temporary;
            }}
            for (int j = 0; j < k; ++j) {{
                PetscScalar temporary = factor[k*n + j];
                factor[k*n + j] = factor[pivot*n + j];
                factor[pivot*n + j] = temporary;
            }}
            int temporary = permutation[k];
            permutation[k] = permutation[pivot];
            permutation[pivot] = temporary;
        }}
        factor[k*n + k] = sqrt(fmax(matrix[k*n + k], 0.0));
        for (int i = k + 1; i < n; ++i)
            factor[i*n + k] =
                matrix[i*n + k] / factor[k*n + k];
        for (int i = k + 1; i < n; ++i)
            for (int j = k + 1; j < n; ++j)
                matrix[i*n + j] -=
                    factor[i*n + k] * factor[j*n + k];
    }}
    for (int i = 0; i < n*dimension; ++i) {{
        permuted[i] = 0.0;
        rhs[i] = 0.0;
    }}
    for (int component = 0; component < dimension; ++component) {{
        for (int i = 0; i < n; ++i)
            for (int j = 0; j <= i; ++j)
                permuted[i*dimension + component] +=
                    factor[i*n + j] * normal[j*dimension + component];
        for (int i = 0; i < n; ++i)
            rhs[permutation[i]*dimension + component] =
                permuted[i*dimension + component];
        /* Solve M_K output = rhs using the cached M_K Cholesky factor. */
        for (int i = 0; i < n; ++i) {{
            PetscScalar value = rhs[i*dimension + component];
            for (int j = 0; j < i; ++j)
                value -= mass_factor[i*n + j] * work[j];
            work[i] = value / mass_factor[i*n + i];
        }}
        for (int i = n - 1; i >= 0; --i) {{
            PetscScalar value = work[i];
            for (int j = i + 1; j < n; ++j)
                value -= mass_factor[j*n + i]
                    * output[j*dimension + component];
            output[i*dimension + component] =
                value / mass_factor[i*n + i];
        }}
    }}
}}
"""

    def sample(self, rho_h):
        """Draw one noise realisation from the original DG density rho_h."""
        with PETSc.Log.Event("dk p+1 assign density"):
            self._rho_weight.assign(rho_h)
        with PETSc.Log.Event("dk p+1 draw Gaussian coefficients"):
            self._unit_noise.dat.data[:] = self.rng.standard_normal(
                self._unit_noise.dat.data.shape
            )
        with PETSc.Log.Event("dk p+1 factorise weighted mass"):
            self._factor_loop()
        return self.field

    def variational_form(self, test_function):
        """Noise load sqrt(2*kappa*dt/N) * (field, G_h test_function)."""
        n = FacetNormal(self.mesh)
        return self.coefficient * (
            inner(self.field, grad(test_function)) * dx
            - inner(avg(self.field), jump(test_function, n)) * dS
        )
