from firedrake import *


def cg_diffusion_form(u, v):
    """
    Continuous Galerkin diffusion bilinear form.

    Args:
    - u: firedrake.TrialFunction
    - v: firedrake.TestFunction
    """
    return inner(grad(u), grad(v)) * dx


def discrete_gradient_form(mesh, u, tau):
    """
    Bilinear form defining the discrete gradient:

        (G_h u, tau) = b_h(u, tau)

    where G_h maps DG(p) into VectorDG(p+1).

    Assumes periodic boundary conditions.

    Args:
        mesh: Firedrake mesh
        u: scalar DG trial function
        tau: vector DG test function
    """
    n = FacetNormal(mesh)

    return (
        inner(grad(u), tau) * dx
        - inner(jump(u, n), avg(tau)) * dS
    )
