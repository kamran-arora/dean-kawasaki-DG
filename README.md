# A discontinuous Galerkin approximation of the Dean-Kawasaki equation

Reference implementation for the paper *A discontinuous Galerkin approximation of the Dean-Kawasaki equation* ([arXiv](https://arxiv.org/abs/2609.06681)).

`dean-kawasaki-DG` is the library; `experiments/` contains the scripts that reproduce the results in the paper.

The code is written using the [Firedrake](https://github.com/firedrakeproject/firedrake) finite element library.

## Key features

- General and efficient implementation of the noise construction given in the paper
- Semi-implicit, arbitrary order cG and dG solvers for the heat and Dean--Kawasaki equations 
- Examples of how to include external/interaction potentials treated with upwinding
- An example of implementing a reflecting Neumann boundary condition

## Reproducing figures

To reproduce the convergence plots, you first need to run ```dk_monte_carlo.py``` for $p=1,2$. The resulting outputs can then be post-processed to produce Figure 1 and Figure 2.

The following can be run as standalone notebooks
- Figure 3a: [external_potential.ipynb](experiments/external_potential.ipynb)
- Figure 3b: [external_potential.ipynb](experiments/external_potential.ipynb)
- Figure 4: [interaction_potential.ipynb](experiments/interaction_potential.ipynb)
- Figure 5: [RBM.ipynb](experiments/RBM.ipynb) (requires gmsh)

## Future development

- [ ] integrate external potentials and interaction potentials into the solver API
- [ ] integrate a zero-flux Neumann boundary condition into the solver API

#### !!! Important: The implementation of the noise in ```_noise.py``` uses PyOP2 and thus requires a version of Firedrake that uses PyOP2. In the future we will update the code to use PyOP3 which was recently merged into the main branch of Firedrake after development of this repository was completed.