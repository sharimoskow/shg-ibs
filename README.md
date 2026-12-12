# Inverse Born series for second harmonic generation

Research code accompanying the paper *Forward and inverse Born series for
scattering problems with second harmonic generation* by Ross McNeill and
Shari Moskow (Drexel University) and John C. Schotland (Yale University),
[arXiv:2611.38949](https://arxiv.org/abs/2611.38949).

The code computes forward and inverse Born series for the reduced scalar model
of second harmonic generation (SHG),

    (Δ + k²)  u₁ = −8π k² η u₁ u₂,     ∂u₁/∂ν − i k u₁ = g,
    (Δ + 4k²) u₂ = −16π k² η u₁²,      ∂u₂/∂ν − 2 i k u₂ = 0,

on the unit square, with impedance boundary conditions, and for the full
scalar SHG model with unknown linear and quadratic susceptibilities. The
unknown is recovered from boundary measurements of both fields for several
sources and wavenumbers.

## What is in the repository

| Path | Contents |
|---|---|
| `src/shg_ibs_2d_sparse.py` | Sparse 2-D solver for the reduced model: nonlinear forward problem, Born series of the fields, first order operator, truncated SVD, inverse Born series |
| `src/shg_full_2d.py` | The same for the full model with linear and quadratic susceptibilities |
| `run_fine_2d.py` | Reconstructions for the reduced model (Section 5 of the paper) |
| `run_full_shg_2d.py` | Reconstructions for the full model (Section 6) |
| `make_paper_figures.py` | Figures for the reduced model, from saved reconstructions |
| `tests/` | Unit tests |
| `legacy/` | Earlier experiments, not used in the paper |

## Installation

Python 3.10 or newer. In a virtual environment:

    python3 -m pip install -e ".[test]"
    python3 -m pytest -q

## Reproducing the numerical results

The data are computed on a 128×128 grid and the inversion uses a 64×64 grid.
There are 12 wavenumbers and 20 sources per wavenumber. The first run
assembles the first order operator and stores its eigendecomposition in
`output/`; later runs reuse it. Each command writes a folder with the
reconstructions (`ibsN.csv`, `projection.csv`), the errors (`summary.csv`) and
the parameters (`parameters.csv`).

Reduced model, Gaussian inclusion (Table 1, Figures 1 and 2):

    python3 run_fine_2d.py --example gaussian --gamma 0.35 --order 11 --output output/hc_gaussian_g0.35
    python3 run_fine_2d.py --example gaussian --gamma 0.5  --order 11 --output output/hc_gaussian_g0.5
    python3 run_fine_2d.py --example gaussian --gamma 0.6  --order 11 --output output/hc_gaussian_g0.6

Reduced model, piecewise constant susceptibility (Table 2, Figure 3):

    python3 run_fine_2d.py --example piecewise --gamma 0.3 --order 11 --output output/hc_piecewise_g0.3

Full model (Table 3, Figure 4):

    python3 run_full_shg_2d.py --eta1-amplitude 0.02 --gamma 1.0 --output output/full_shg_g1_a002
    python3 run_full_shg_2d.py --eta1-amplitude 0.06 --gamma 1.0 --output output/full_shg_g1_a006
    python3 run_full_shg_2d.py --eta1-amplitude 0.06 --gamma 0.5 --output output/full_shg_g05_a006

Figures (written to `output/paper_figures/`):

    python3 make_paper_figures.py
    cp output/full_shg_g1_a006/full_shg.png output/paper_figures/full_shg.png

The same steps are available as `make reduced`, `make full` and
`make figures`.

In the reduced model the data only depend on the source strength γ and the
susceptibility η through the product γη, so the examples use a susceptibility
of order one and a weak source.

## Earlier experiments

The folder `legacy/` contains scripts and modules from earlier stages of the
project (dense solvers, Neumann boundary conditions, smaller grids). They are
not used for the results in the paper. They are self-contained; see
`legacy/README.md`.

## License and citation

The code is released under the MIT license (see `LICENSE`). If you use it,
please cite the paper; see `CITATION.cff`.
