"""Reproduce the refined same-grid validation figure used in the draft.

This is retained only as a discrete code-validation experiment.  Publishable
reconstructions should instead use run_piecewise_refined_2d.py, whose forward
data and inverse Born operators are computed on different grids.
"""
from pathlib import Path
import csv
import numpy as np

from run_piecewise_refined_2d import target_on_grid
from run_refined_2d import panel
from shg_ibs import (
    SquareExperiment,
    SquareSHG,
    filtered_pseudoinverse,
    fourier_flux,
    inverse_born_2d,
)


def make_validation_experiment(n=19, count=32, source_scale=5e-5):
    """Original same-grid acquisition set used for the manuscript table."""
    accepted = []
    for k in np.linspace(0.72, 12.4, 180):
        model = SquareSHG(n, float(k))
        if np.linalg.cond(model.a1) < 2e4 and np.linalg.cond(model.a2) < 2e4:
            accepted.append(float(k))
    chosen = [accepted[j] for j in np.linspace(0, len(accepted)-1, count, dtype=int)]
    acquisitions = []
    for j, k in enumerate(chosen):
        base = fourier_flux(n, j % 8, 2*np.pi*j/count)
        acquisitions.append((SquareSHG(n, k), tuple(source_scale*v for v in base)))
    return SquareExperiment(acquisitions)


def main():
    out = Path("output/piecewise_refined2d")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260812)
    gamma = 5e-5
    n = 19
    ex = make_validation_experiment(n=n, source_scale=gamma)
    truth = target_on_grid(n)
    eta = truth.reshape(-1)
    cutoff = 1e-6
    a = ex.first_born_matrix()
    ap, s = filtered_pseudoinverse(a, relative_cutoff=cutoff)
    projection = ap @ (a @ eta)
    exact = ex.data(eta)
    noise_level = 1e-5
    noise = rng.normal(size=exact.size) + 1j * rng.normal(size=exact.size)
    noise *= noise_level * np.linalg.norm(exact) / np.linalg.norm(noise)
    recs, _, _ = inverse_born_2d(ex, exact + noise, order=7, cutoff=cutoff)
    projerr = np.linalg.norm(projection.real - eta) / np.linalg.norm(eta)
    errors = [np.linalg.norm(r.real - eta) / np.linalg.norm(eta) for r in recs]
    arrays = [truth, projection.real.reshape(truth.shape)] + [
        recs[j].real.reshape(truth.shape) for j in (0, 2, 4, 6)
    ]
    panel(
        out / "paper_piecewise_10to1.png",
        arrays,
        ["target", "projection", "IBS 1", "IBS 3", "IBS 5", "IBS 7"],
        10.0,
    )
    np.savetxt(out / "ibs7.csv", arrays[-1], delimiter=",")
    with (out / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "positive_contrast", "negative_contrast", "source_scale",
            "noise_relative", "projection_error", "ibs1", "ibs3",
            "ibs5", "ibs7", "condition_number",
        ])
        writer.writerow([
            10.0, -6.0, gamma, noise_level, projerr, errors[0], errors[2],
            errors[4], errors[6], s[0] / s[-1],
        ])


if __name__ == "__main__":
    main()
