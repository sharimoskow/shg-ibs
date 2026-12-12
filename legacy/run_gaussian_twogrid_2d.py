"""Genuine nonaligned two-grid reconstruction of a narrow Gaussian.

The data and reconstruction grids have coprime interval counts, so no interior
nodes coincide.  The Gaussian is defined analytically and sampled separately
on the two grids.  This script reports both relative L2 error and a positive-
mass second-moment width, making the sharpening produced by higher IBS orders
quantitative rather than solely visual.
"""
from pathlib import Path
import argparse
import csv

import numpy as np

from shg_ibs import (
    SquareSHG,
    filtered_pseudoinverse,
    inverse_born_2d,
    validate_nonaligned_grids,
)
from run_piecewise_refined_2d import (
    continuum_safe_frequencies,
    localized_flux,
    make_experiment,
    panel,
    transfer_periodic_boundary,
    two_grid_data,
)


def gaussian_target(n, amplitude=0.1, center=(0.371, 0.433), sigma=0.07):
    """Sample one analytic Gaussian on the interior nodes of an n-by-n grid."""
    x = np.linspace(0, 1, n)[1:-1]
    xx, yy = np.meshgrid(x, x)
    cx, cy = center
    return amplitude * np.exp(-((xx-cx)**2 + (yy-cy)**2)/(2*sigma**2))


def transferred_fine_born_data(coarse, fine_n, eta_fine, source_scale):
    """Fine-grid first Born data sampled at the coarse detector locations."""
    blocks = []
    frequencies = sorted({k for k, _, _ in coarse.source_specs})
    models = {k: SquareSHG(fine_n, k) for k in frequencies}
    for cm, (k, side, center) in zip(
            (pair[0] for pair in coarse.acquisitions), coarse.source_specs):
        fm = models[k]
        flux = localized_flux(
            fine_n, side, center, coarse.source_width, source_scale)
        u1, u2 = fm.field_series({1: eta_fine}, flux, 1)
        d1 = fm.observe(u1[1], u2[1])
        nb = len(fm.boundary)
        blocks.append(np.r_[
            transfer_periodic_boundary(d1[:nb], fine_n, cm.n),
            transfer_periodic_boundary(d1[nb:], fine_n, cm.n),
        ])
    return np.concatenate(blocks)


def gaussian_metrics(z, n, true_center):
    """Return peak, centroid error, mass width, and half-maximum width."""
    z = np.maximum(np.real(np.asarray(z).reshape(n-2, n-2)), 0)
    x = np.linspace(0, 1, n)[1:-1]
    xx, yy = np.meshgrid(x, x)
    mass = float(np.sum(z))
    if mass == 0:
        return 0.0, float("nan"), float("nan"), float("nan")
    cx = float(np.sum(z*xx)/mass)
    cy = float(np.sum(z*yy)/mass)
    width = float(np.sqrt(np.sum(z*((xx-cx)**2+(yy-cy)**2))/(2*mass)))
    center_error = float(np.hypot(cx-true_center[0], cy-true_center[1]))
    half_max_area = float(np.sum(z >= 0.5*np.max(z)))/(n-1)**2
    half_max_sigma = float(
        np.sqrt(half_max_area/np.pi)/np.sqrt(2*np.log(2)))
    return float(np.max(z)), center_error, width, half_max_sigma


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce the paper's genuinely nonaligned two-grid Gaussian "
            "inverse Born series experiment."
        )
    )
    parser.add_argument("--inverse-grid", type=int, default=32,
                        help="reconstruction grid points per side (default: 32)")
    parser.add_argument("--forward-grid", type=int, default=35,
                        help="data grid points per side (default: 35)")
    parser.add_argument("--source-scale", type=float, default=0.50)
    parser.add_argument("--cutoff", type=float, default=0.01,
                        help="relative truncated-SVD cutoff")
    parser.add_argument("--amplitude", type=float, default=0.10)
    parser.add_argument("--sigma", type=float, default=0.07)
    parser.add_argument("--order", type=int, default=5)
    parser.add_argument("--max-frequency", type=float, default=5.9)
    parser.add_argument("--sources-per-side", type=int, default=5)
    parser.add_argument("--noise-level", type=float, default=1e-5)
    parser.add_argument(
        "--output", type=Path, default=Path("output/gaussian_twogrid2d_paper"))
    args = parser.parse_args()

    coarse_n, fine_n = args.inverse_grid, args.forward_grid
    validate_nonaligned_grids(coarse_n, fine_n)

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    center = (0.371, 0.433)
    frequencies = [k for k in continuum_safe_frequencies()
                   if k <= args.max_frequency]
    centers = np.linspace(0.1, 0.9, args.sources_per_side)
    ex = make_experiment(
        n=coarse_n, source_scale=args.source_scale,
        frequencies=frequencies, centers=centers)

    truth = gaussian_target(coarse_n, args.amplitude, center, args.sigma)
    eta = truth.reshape(-1)
    fine_truth = gaussian_target(fine_n, args.amplitude, center, args.sigma)
    eta_fine = fine_truth.reshape(-1)

    print(f"assembling K1 on the {coarse_n}x{coarse_n} reconstruction grid",
          flush=True)
    a = ex.first_born_matrix()
    ap, singular_values = filtered_pseudoinverse(
        a, relative_cutoff=args.cutoff)
    projection = ap @ (a @ eta)
    retained = int(np.sum(singular_values > args.cutoff*singular_values[0]))

    print(f"generating nonlinear data on the nonaligned {fine_n}x{fine_n} grid",
          flush=True)
    exact = two_grid_data(ex, fine_n, eta_fine, args.source_scale)
    rng = np.random.default_rng(20260821)
    noise = rng.normal(size=exact.size) + 1j*rng.normal(size=exact.size)
    noise *= args.noise_level*np.linalg.norm(exact)/np.linalg.norm(noise)

    print(f"computing the inverse Born series through order {args.order}",
          flush=True)
    recs, _, _ = inverse_born_2d(
        ex, exact+noise, order=args.order, cutoff=args.cutoff,
        first_born_matrix=a, pseudoinverse=ap,
        singular_values=singular_values)

    print("measuring the independent-grid first Born discrepancy", flush=True)
    fine_born = transferred_fine_born_data(
        ex, fine_n, eta_fine, args.source_scale)
    coarse_born = a @ eta
    born_mismatch = np.linalg.norm(fine_born-coarse_born)/np.linalg.norm(fine_born)

    names = ["projection"] + [f"ibs{j}" for j in range(1, args.order+1)]
    vectors = [projection] + recs
    errors = [np.linalg.norm(v.real-eta)/np.linalg.norm(eta) for v in vectors]
    metrics = [gaussian_metrics(v, coarse_n, center) for v in vectors]
    true_metrics = gaussian_metrics(eta, coarse_n, center)

    odd_orders = [j for j in range(1, args.order+1, 2)]
    arrays = [truth, projection.real.reshape(truth.shape)]
    arrays.extend(recs[j-1].real.reshape(truth.shape) for j in odd_orders)
    labels = ["target", "projection"] + [f"IBS {j}" for j in odd_orders]
    panel(out/"paper_gaussian.png", arrays, labels, args.amplitude)
    for name, vector in zip(names, vectors):
        np.savetxt(out/f"{name}.csv", vector.real.reshape(truth.shape), delimiter=",")

    with (out/"summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "name", "relative_l2_error", "peak", "center_error",
            "positive_mass_width", "half_max_sigma",
            "forward_grid", "inverse_grid", "shared_interior_nodes",
            "frequency_count", "sources_per_frequency", "source_scale",
            "noise_relative", "svd_cutoff", "retained_modes",
            "first_born_grid_mismatch", "true_peak", "true_mass_width",
            "true_half_max_sigma",
        ])
        for name, error, (peak, center_error, width, half_max_sigma) in zip(
                names, errors, metrics):
            writer.writerow([
                name, error, peak, center_error, width, half_max_sigma,
                fine_n, coarse_n, 0,
                len(frequencies), 4*args.sources_per_side, args.source_scale,
                args.noise_level, args.cutoff, retained, born_mismatch,
                true_metrics[0], true_metrics[2], true_metrics[3],
            ])
    print((out/"summary.csv").read_text(), end="")


if __name__ == "__main__":
    main()
