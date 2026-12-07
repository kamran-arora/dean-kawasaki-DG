"""Deterministic Dean--Kawasaki initial data following Appendix E.

For a smooth *normalised* strictly positive density rho0:
  1. partition [a,b]^d into N rectangles of rho0-mass 1/N;
  2. place one particle at the rho0-weighted barycentre of each rectangle;
  3. use rho_{0,h} = I_h rho0 + (1 - integral I_h rho0)/|Omega|
     as the FE initial condition (see ``mass_corrected_fe_density``).

The partitions/integrals are computed numerically, not symbolically: the
mathematical Appendix E estimates hold for exact equal-mass rectangles and
exact weighted barycentres. Check the returned ``max_relative_cell_mass_error``
and run the observable diagnostics before using these in a convergence study.

Only the deterministic Appendix E construction is retained. In particular,
there are no random-inverse, rejection, or jittered-grid sampling backends.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Callable, Sequence

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import PchipInterpolator


Array = np.ndarray
Domain = Sequence[tuple[float, float]] | tuple[float, float]

__all__ = [
    "ParticleConfiguration",
    "generate_initial_particles",
    "appendix_e_particles_1d",
    "appendix_e_particles_2d",
    "mass_corrected_fe_density",
    "initial_observable_error",
]


@dataclass(frozen=True)
class ParticleConfiguration:
    particles: Array                         # (N, d)
    cells: Array                             # (N, d, 2)
    method: str
    requested_count: int
    actual_count: int
    dimension: int
    domain: tuple[tuple[float, float], ...]
    metadata: dict[str, object] = field(default_factory=dict)


def _domain(domain: Domain) -> tuple[tuple[float, float], ...]:
    if (len(domain) == 2 and np.isscalar(domain[0])
            and np.isscalar(domain[1])):
        out = ((float(domain[0]), float(domain[1])),)
    else:
        out = tuple((float(a), float(b)) for a, b in domain)
    if len(out) not in (1, 2):
        raise ValueError("Only 1D and 2D periodic rectangles are supported")
    for a, b in out:
        if not np.isfinite([a, b]).all() or not a < b:
            raise ValueError("Each domain interval must have finite a < b")
    return out


def _density_values(density: Callable, *coords: Array) -> Array:
    shape = np.broadcast_shapes(*(np.shape(x) for x in coords))
    values = np.broadcast_to(np.asarray(density(*coords), dtype=float), shape)
    if not np.all(np.isfinite(values)):
        raise ValueError("Density returned non-finite values")
    if np.any(values <= 0):
        raise ValueError("Appendix E requires a strictly positive density")
    return values


def _gauss(order: int):
    if order < 2:
        raise ValueError("quadrature_order must be at least 2")
    return leggauss(order)


def _integrate_1d_intervals(
    f: Callable, left: Array, right: Array, order: int, *,
    moment: bool = False, batch_size: int = 32768,
):
    """Batched Gauss integration over independent 1D intervals."""
    nodes, weights = _gauss(order)
    left = np.atleast_1d(np.asarray(left, dtype=float))
    right = np.atleast_1d(np.asarray(right, dtype=float))
    if left.shape != right.shape:
        raise ValueError("Mismatched interval arrays")
    output = np.empty_like(left)
    first = np.empty_like(left) if moment else None
    for i in range(0, left.size, batch_size):
        sl = slice(i, min(i + batch_size, left.size))
        centers = 0.5 * (left[sl] + right[sl])[:, None]
        scales = 0.5 * (right[sl] - left[sl])[:, None]
        x = centers + scales * nodes[None, :]
        vals = _density_values(f, x)
        wv = weights[None, :] * vals
        output[sl] = np.sum(wv, axis=1) * scales[:, 0]
        if moment:
            first[sl] = np.sum(wv * x, axis=1) * scales[:, 0]
    return (output, first) if moment else output


def _inverse_cdf(
    f: Callable[[Array], Array], a: float, b: float,
    *, grid_size: int, quadrature_order: int,
):
    """Numerical inverse CDF; integrates density in each grid cell by Gauss rule."""
    if grid_size < 8:
        raise ValueError("grid_size must be at least 8")
    edges = np.linspace(a, b, grid_size + 1)
    masses = _integrate_1d_intervals(
        f, edges[:-1], edges[1:], quadrature_order
    )
    total = float(np.sum(masses))
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Density must have positive finite mass")
    cdf = np.empty(grid_size + 1)
    cdf[0] = 0.0
    cdf[1:] = np.cumsum(masses) / total
    cdf[-1] = 1.0
    if np.any(np.diff(cdf) <= 0):
        raise ValueError("CDF is not strictly increasing")
    inverse_guess = PchipInterpolator(cdf, edges, extrapolate=False)

    def inverse(quantiles):
        """Invert the numerically integrated CDF, then correct by Newton.

        The correction matters for very large N: otherwise interpolation
        errors in the inverse CDF can exceed the O(N^-2) barycentre error.
        """
        quantiles = np.asarray(quantiles, dtype=float)
        x = np.asarray(inverse_guess(quantiles), dtype=float)
        # CDF(x) = CDF(grid-left) + integral_grid-left^x f.
        # Two corrections suffice when the PCHIP initial guess is close.
        for _ in range(2):
            ix = np.clip(np.searchsorted(edges, x, side="right") - 1,
                         0, grid_size - 1)
            partial = _integrate_1d_intervals(
                f, edges[ix], x, quadrature_order
            )
            remaining = quantiles * total - (cdf[ix] * total + partial)
            x = np.clip(x + remaining / _density_values(f, x), a, b)
        return x

    return inverse, total


def _check_probability_mass(mass: float, *, tolerance: float):
    if abs(mass - 1.0) > tolerance:
        raise ValueError(
            f"rho0 must be a normalised probability density: "
            f"numerical integral = {mass:.12g}, tolerance = {tolerance}. "
            "Normalise the density analytically (or numerically) before using it "
            "for both the particles and the FE initial condition."
        )


def appendix_e_particles_1d(
    density: Callable[[Array], Array],
    count: int,
    *,
    domain: tuple[float, float] = (0.0, 2.0 * np.pi),
    grid_size: int | None = None,
    quadrature_order: int = 12,
    mass_tolerance: float = 1e-8,
) -> ParticleConfiguration:
    """Equal-density-mass intervals and exact-in-principle weighted barycentres.

    N intervals R_i satisfy integral_{R_i} rho0 = 1/N, and the particles
    are X_i = N integral_{R_i} x rho0(x) dx. Numerical quadrature is used.
    For smooth rho0, the ideal construction has weak error O(N^{-2}).
    """
    if int(count) != count or count <= 0:
        raise ValueError("count must be a positive integer")
    count = int(count)
    (a, b), = _domain(domain)
    if grid_size is None:
        # Cubic inverse-CDF interpolation: ample accuracy without an O(N) grid.
        grid_size = max(4096, int(np.ceil(4 * count ** (1.0 / 2.0))))

    inverse, total = _inverse_cdf(
        density, a, b, grid_size=grid_size,
        quadrature_order=quadrature_order,
    )
    _check_probability_mass(total, tolerance=mass_tolerance)
    cuts = np.asarray(inverse(np.linspace(0.0, 1.0, count + 1)))
    cuts[0], cuts[-1] = a, b
    mass, first = _integrate_1d_intervals(
        density, cuts[:-1], cuts[1:], quadrature_order, moment=True
    )
    points = (first / mass)[:, None]
    cells = np.stack((cuts[:-1], cuts[1:]), axis=-1)[:, None, :]
    max_rel = float(np.max(np.abs(count * mass / total - 1.0)))
    return ParticleConfiguration(
        particles=points, cells=cells,
        method="appendix-e-barycentre", requested_count=count,
        actual_count=count, dimension=1, domain=((a, b),),
        metadata={
            "grid_size": grid_size,
            "quadrature_order": quadrature_order,
            "estimated_density_mass": total,
            "max_relative_cell_mass_error": max_rel,
            "quadrature_bound": "ideal O(N^-2), plus numerical integration error",
        },
    )


def _integrate_rectangles(
    density: Callable[[Array, Array], Array],
    rectangles: Array,
    *,
    order: int,
    batch_size: int = 1024,
):
    """Return masses and both first moments of rectangular cells."""
    nodes, weights = _gauss(order)
    n = len(rectangles)
    mass = np.empty(n)
    moment_x = np.empty(n)
    moment_y = np.empty(n)
    for i in range(0, n, batch_size):
        sl = slice(i, min(i + batch_size, n))
        rc = rectangles[sl]
        cx = 0.5 * (rc[:, 0, 0] + rc[:, 0, 1])
        cy = 0.5 * (rc[:, 1, 0] + rc[:, 1, 1])
        sx = 0.5 * (rc[:, 0, 1] - rc[:, 0, 0])
        sy = 0.5 * (rc[:, 1, 1] - rc[:, 1, 0])
        x = cx[:, None, None] + sx[:, None, None] * nodes[None, :, None]
        y = cy[:, None, None] + sy[:, None, None] * nodes[None, None, :]
        vals = _density_values(density, x, y)
        wg = weights[None, :, None] * weights[None, None, :] * vals
        jac = sx * sy
        mass[sl] = np.sum(wg, axis=(1, 2)) * jac
        moment_x[sl] = np.sum(wg * x, axis=(1, 2)) * jac
        moment_y[sl] = np.sum(wg * y, axis=(1, 2)) * jac
    return mass, moment_x, moment_y


def appendix_e_particles_2d(
    density: Callable[[Array, Array], Array],
    count: int,
    *,
    domain: Sequence[tuple[float, float]] = ((0.0, 2.0 * np.pi),) * 2,
    grid_size: int = 1024,
    quadrature_order: int = 12,
    mass_tolerance: float = 1e-8,
) -> ParticleConfiguration:
    """Appendix E: equal-mass slabs, then conditional equal-mass y-intervals.

    Constructs exactly N axis-parallel rectangles and one density-weighted
    barycentre in each. The ideal weak error is O(N^-1) in d=2.
    Numerical integration and inverse-CDF interpolation add approximation.
    """
    if int(count) != count or count <= 0:
        raise ValueError("count must be a positive integer")
    count = int(count)
    bounds = _domain(domain)
    if len(bounds) != 2:
        raise ValueError("2D requires two domain intervals")
    (a, b), (c, d) = bounds
    nodes, weights = _gauss(quadrature_order)

    # Marginal in x, integrated with a high-order rule in y.
    yq = 0.5 * (c + d) + 0.5 * (d - c) * nodes
    wy = 0.5 * (d - c) * weights

    def marginal_x(x):
        return np.sum(
            _density_values(density, x[..., None], yq) * wy, axis=-1
        )

    inverse_x, total = _inverse_cdf(
        marginal_x, a, b,
        grid_size=grid_size, quadrature_order=quadrature_order,
    )
    _check_probability_mass(total, tolerance=mass_tolerance)

    slabs = max(1, int(np.floor(np.sqrt(count))))
    base, remainder = divmod(count, slabs)
    counts = np.full(slabs, base, dtype=int)
    counts[:remainder] += 1

    mass_fractions = np.concatenate(([0.0], np.cumsum(counts) / count))
    x_edges = np.asarray(inverse_x(mass_fractions))
    x_edges[0], x_edges[-1] = a, b

    cells = np.empty((count, 2, 2), dtype=float)
    cursor = 0
    for left, right, nj in zip(
        x_edges[:-1], x_edges[1:], counts, strict=True
    ):
        # Marginal in y conditional on the slab [left, right]. Its
        # cumulative mass is partitioned into nj equal portions.
        xq = 0.5 * (left + right) + 0.5 * (right - left) * nodes
        wx = 0.5 * (right - left) * weights

        def marginal_y(y):
            return np.sum(
                _density_values(density, xq, y[..., None]) * wx,
                axis=-1,
            )

        inverse_y, _ = _inverse_cdf(
            marginal_y, c, d,
            grid_size=grid_size, quadrature_order=quadrature_order,
        )
        y_edges = np.asarray(inverse_y(np.linspace(0, 1, nj + 1)))
        y_edges[0], y_edges[-1] = c, d
        dest = slice(cursor, cursor + nj)
        cells[dest, 0, 0] = left
        cells[dest, 0, 1] = right
        cells[dest, 1, 0] = y_edges[:-1]
        cells[dest, 1, 1] = y_edges[1:]
        cursor += nj

    mass, moment_x, moment_y = _integrate_rectangles(
        density, cells, order=quadrature_order
    )
    points = np.column_stack((moment_x / mass, moment_y / mass))
    max_rel = float(np.max(np.abs(count * mass / total - 1.0)))
    return ParticleConfiguration(
        particles=points, cells=cells,
        method="appendix-e-barycentre", requested_count=count,
        actual_count=count, dimension=2, domain=bounds,
        metadata={
            "grid_size": grid_size,
            "quadrature_order": quadrature_order,
            "estimated_density_mass": total,
            "max_relative_cell_mass_error": max_rel,
            "number_of_x_slabs": slabs,
            "quadrature_bound": "ideal O(N^-1), plus numerical integration error",
        },
    )


def generate_initial_particles(
    *,
    count: int,
    density: Callable,
    domain: Domain = ((0.0, 2.0 * np.pi),),
    method: str = "appendix-e",
    grid_size: int | None = None,
    quadrature_order: int = 12,
    mass_tolerance: float = 1e-8,
) -> ParticleConfiguration:
    """Single entry point for deterministic p=1,2 Appendix E particles.

    The density must be a NumPy callable, strictly positive and normalised.
    The return value contains ``particles`` of shape (N, d).
    """
    if method != "appendix-e":
        raise ValueError("Only method='appendix-e' is supported")
    domain_tuple = _domain(domain)
    if len(domain_tuple) == 1:
        return appendix_e_particles_1d(
            density, count, domain=domain_tuple[0],
            grid_size=grid_size,
            quadrature_order=quadrature_order,
            mass_tolerance=mass_tolerance,
        )
    return appendix_e_particles_2d(
        density, count, domain=domain_tuple,
        grid_size=1024 if grid_size is None else grid_size,
        quadrature_order=quadrature_order,
        mass_tolerance=mass_tolerance,
    )


def mass_corrected_fe_density(
    mesh, degree: int, density_expression, *,
    family: str = "DG", variant: str = "equispaced",
    target_mass: float = 1.0, quadrature_degree: int | None = None,
):
    """Construct rho_{0,h} = I_h rho0 + constant, exactly as in Appendix E.

    ``density_expression`` is the smooth, normalised Firedrake/UFL rho0.
    Works for DG or CG; the theorem's initial datum is DG. Interpolation
    and (numerically integrated) mass correction are on the actual FEM mesh.
    Strict pointwise positivity requires sufficiently fine h and must be
    independently checked; it is *not* guaranteed on arbitrary coarse meshes.
    """
    from firedrake import Function, FunctionSpace, Constant, assemble, dx

    if degree not in (1, 2):
        raise ValueError("Appendix E's explicit proof covers p=1,2")
    if family not in {"CG", "DG"}:
        raise ValueError("family must be 'CG' or 'DG'")
    V = FunctionSpace(mesh, family, degree, variant=variant)
    rho_h = Function(V, name="rho0_appendix_E")
    rho_h.interpolate(density_expression)
    q = quadrature_degree or max(12, 2 * degree + 6)
    smooth_mass = float(assemble(density_expression * dx(degree=q)))
    if not np.isclose(smooth_mass, target_mass, rtol=0, atol=1e-8):
        raise ValueError(
            f"Continuous initial density has mass {smooth_mass}, "
            f"not target mass {target_mass}. Normalise it first."
        )
    volume = float(assemble(Constant(1.0) * dx(domain=mesh)))
    correction = (target_mass - float(assemble(rho_h * dx))) / volume
    rho_h.assign(rho_h + correction)
    return rho_h


def initial_observable_error(
    config: ParticleConfiguration,
    rho_h,
    observable_numpy: Callable,
    observable_ufl,
) -> dict[str, float]:
    """Numerical check of Assumption dG1(3b) for ONE smooth observable.

    Computes |N^-1 sum phi(X_i) - (rho_{0,h}, I_h phi)|.
    Passing one observable cannot establish the uniform dG1 estimate.
    """
    from firedrake import Function, assemble, dx

    coords = tuple(config.particles[:, k] for k in range(config.dimension))
    values = np.broadcast_to(np.asarray(observable_numpy(*coords), float),
                             (config.actual_count,))
    phi_h = Function(rho_h.function_space()).interpolate(observable_ufl)
    discrete = float(assemble(rho_h * phi_h * dx))
    particles = float(np.mean(values))
    return {
        "particle_pairing": particles,
        "fe_pairing": discrete,
        "absolute_initial_weak_error": abs(particles - discrete),
    }
