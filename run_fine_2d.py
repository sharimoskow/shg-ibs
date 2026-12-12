"""Fine-grid reconstructions for the reduced SHG inverse Born series.

This script produces the numerical results in the manuscript.  It uses the
sparse solver in ``src/shg_ibs_2d_sparse.py`` with impedance boundary
conditions, a 64x64 reconstruction grid and a 128x128 data grid (63 and 127
intervals per side, which are relatively prime, so no interior nodes of the two
grids coincide).  The coefficient is sampled separately on the two grids, and
the nonlinear data are computed on the fine grid by Newton's method.

Examples
--------
    python3 run_fine_2d.py --example gaussian
    python3 run_fine_2d.py --example piecewise
"""
from pathlib import Path
from math import gcd
import argparse
import csv
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from src.shg_ibs_2d_sparse import (
    SparseSquareSHG, SparseExperiment, TSVDInverse, inverse_born_sparse,
    inverse_born_sparse_stored)


# ---------------------------------------------------------------- targets
def interior_grid(n):
    x = np.linspace(0, 1, n)[1:-1]
    return np.meshgrid(x, x)


def gaussian_target(n, amplitude=1.0, center=(0.371, 0.433), sigma=0.07):
    xx, yy = interior_grid(n)
    cx, cy = center
    return amplitude*np.exp(-((xx-cx)**2 + (yy-cy)**2)/(2*sigma**2))


def piecewise_target(n, disk=1.0, box=0.6):
    xx, yy = interior_grid(n)
    z = np.zeros_like(xx)
    z[(xx-.34)**2 + (yy-.42)**2 <= .15**2] = disk
    z[(np.abs(xx-.70) <= .11) & (np.abs(yy-.66) <= .14)] = box
    return z


# ------------------------------------------------------------ acquisition
def localized_flux(n, side, center, width, gamma):
    """Gaussian boundary source of unit integral times gamma on one side."""
    s = np.linspace(0, 1, n)
    bump = np.exp(-.5*((s-center)/width)**2)
    bump /= np.trapezoid(bump, s)
    edges = [np.zeros(n, complex) for _ in range(4)]
    edges[side] = gamma*bump
    return tuple(edges)


def make_experiment(n, freqs, centers, width, gamma, bc):
    models = {k: SparseSquareSHG(n, k, bc) for k in freqs}
    specs = [(k, side, c) for k in freqs for side in range(4) for c in centers]
    acq = [(models[k], localized_flux(n, side, c, width, gamma))
           for k, side, c in specs]
    ex = SparseExperiment(acq)
    ex.specs = specs
    return ex


def transfer(values, n_fine, n_coarse):
    """Periodic linear interpolation of a perimeter trace to coarse nodes."""
    nf, nc = 4*(n_fine-1), 4*(n_coarse-1)
    sf, sc = np.arange(nf)/nf, np.arange(nc)/nc
    xp, yp = np.r_[sf, 1.0], np.r_[values, values[0]]
    return np.interp(sc, xp, yp.real) + 1j*np.interp(sc, xp, yp.imag)


def fine_data(ex, n_fine, eta_fine, width, gamma, bc, born_only=False):
    """Second-harmonic data computed on the fine grid, at coarse detectors."""
    models = {k: SparseSquareSHG(n_fine, k, bc) for k, _, _ in ex.specs}
    out = []
    for j, (k, side, c) in enumerate(ex.specs):
        m = models[k]
        f = localized_flux(n_fine, side, c, width, gamma)
        if born_only:
            u10, _ = m.background(f)
            u2 = m.lu2.solve(m.c2*u10*u10*m.embed(eta_fine))
        else:
            _, u2 = m.solve(eta_fine, f)
        out.append(transfer(u2[m.boundary], n_fine, ex.n))
    return np.array(out)


# --------------------------------------------------------------- metrics
def half_max_width(z, n):
    z = np.maximum(np.real(z).reshape(n-2, n-2), 0)
    area = np.sum(z >= 0.5*z.max())/(n-1)**2
    return float(np.sqrt(area/np.pi)/np.sqrt(2*np.log(2)))


def panel(path, arrays, labels, vmax, n):
    cmap = LinearSegmentedColormap.from_list(
        "div", ["#2b5c8a", "#f2f2f2", "#a8412a"])
    fig, axes = plt.subplots(1, len(arrays), figsize=(2.3*len(arrays), 2.6),
                             constrained_layout=True)
    for ax, a, lab in zip(axes, arrays, labels):
        im = ax.imshow(np.real(a).reshape(n-2, n-2), origin="lower",
                       extent=(0, 1, 0, 1), cmap=cmap, vmin=-vmax, vmax=vmax)
        ax.set_title(lab, fontsize=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.tick_params(labelsize=8)
    fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--example", choices=["gaussian", "piecewise"],
                   default="gaussian")
    p.add_argument("--inverse-grid", type=int, default=64)
    p.add_argument("--forward-grid", type=int, default=128)
    p.add_argument("--bc", choices=["impedance", "neumann"], default="impedance")
    p.add_argument("--kmin", type=float, default=0.75)
    p.add_argument("--kmax", type=float, default=9.5)
    p.add_argument("--frequencies", type=int, default=12)
    p.add_argument("--sources-per-side", type=int, default=5)
    p.add_argument("--source-width", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=None,
                   help="source strength (default depends on the example)")
    p.add_argument("--cutoff", type=float, default=0.03,
                   help="relative truncated-SVD cutoff")
    p.add_argument("--noise", type=float, default=1e-3,
                   help="relative norm of complex Gaussian noise")
    p.add_argument("--order", type=int, default=7)
    p.add_argument("--recompute", action="store_true",
                   help="recompute the field coefficients for each term "
                        "instead of storing them")
    p.add_argument("--seed", type=int, default=20260923)
    p.add_argument("--output", type=Path, default=None)
    a = p.parse_args()

    nc, nf = a.inverse_grid, a.forward_grid
    if nf <= nc or gcd(nc-1, nf-1) != 1:
        raise ValueError("need a finer data grid with relatively prime "
                         "numbers of intervals")
    gamma = a.gamma if a.gamma is not None else (
        {"gaussian": 0.5, "piecewise": 0.3}[a.example])
    out = a.output or Path(f"output/fine_{a.example}")
    out.mkdir(parents=True, exist_ok=True)
    target = gaussian_target if a.example == "gaussian" else piecewise_target
    eta = target(nc).reshape(-1)
    eta_fine = target(nf).reshape(-1)
    freqs = list(np.linspace(a.kmin, a.kmax, a.frequencies))
    centers = np.linspace(.1, .9, a.sources_per_side)

    t0 = time.time()
    ex = make_experiment(nc, freqs, centers, a.source_width, gamma, a.bc)
    print(f"{len(ex.specs)} source-frequency pairs; assembling K1^H K1",
          flush=True)
    # K1 scales like gamma^2, so its eigendecomposition for gamma = 1 can be
    # stored and reused for every source strength
    key = (f"{a.bc}_n{nc}_k{a.kmin}-{a.kmax}x{a.frequencies}"
           f"_s{a.sources_per_side}_w{a.source_width}")
    cache = Path("output")/f"tsvd_cache_real_{key}.npz"
    if cache.exists():
        z = np.load(cache)
        eig = (z["lam"]*gamma**4, z["V"])
        tsvd = TSVDInverse(ex, a.cutoff, eig=eig)
    else:
        tsvd = TSVDInverse(ex, a.cutoff)
        lam, V = tsvd.eig
        keep = np.sqrt(np.maximum(lam, 0)) > 1e-3*np.sqrt(lam[0])
        np.savez(cache, lam=lam[keep]/gamma**4, V=V[:, keep])
    print(f"  retained {tsvd.retained} of {ex.n_unknown} singular values "
          f"({time.time()-t0:.0f}s)", flush=True)
    projection = tsvd.project(eta)

    print("first Born data on both grids", flush=True)
    born_c = ex.apply_k1(eta)
    born_f = fine_data(ex, nf, eta_fine, a.source_width, gamma, a.bc,
                       born_only=True)
    mismatch = np.linalg.norm(born_c-born_f)/np.linalg.norm(born_f)
    print(f"  grid mismatch {mismatch:.4f}", flush=True)

    print(f"nonlinear data on the {nf}x{nf} grid", flush=True)
    sh = fine_data(ex, nf, eta_fine, a.source_width, gamma, a.bc)
    nonlinear_part = np.linalg.norm(sh-born_f)/np.linalg.norm(sh)
    print(f"  relative size of nonlinear part of data {nonlinear_part:.4f}",
          flush=True)
    rng = np.random.default_rng(a.seed)
    noise = rng.normal(size=sh.shape) + 1j*rng.normal(size=sh.shape)
    noise *= a.noise*np.linalg.norm(sh)/np.linalg.norm(noise)

    # the IBS only uses the second harmonic data; the fundamental block is
    # left at zero here since K1^+ annihilates it
    data = np.zeros((len(ex.specs), ex.block), complex)
    data[:, ex.nb:] = sh + noise
    print("inverse Born series", flush=True)
    # both functions give the same terms; the default stores the Born
    # coefficients of the fields between terms (three solves per term)
    series = inverse_born_sparse if a.recompute else inverse_born_sparse_stored
    sums, _ = series(ex, tsvd, data.reshape(-1), a.order)

    rows = [("projection", projection)] + [(f"IBS {m}", sums[m])
                                           for m in sorted(sums)]
    true_width = half_max_width(eta, nc)
    with (out/"summary.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "relative_l2_error", "error_vs_projection",
                    "peak", "half_max_width"])
        w.writerow(["truth", 0, "", float(eta.max()), true_width])
        for name, v in rows:
            w.writerow([name,
                        np.linalg.norm(v.real-eta)/np.linalg.norm(eta),
                        np.linalg.norm(v-projection)/np.linalg.norm(projection),
                        float(v.real.max()), half_max_width(v, nc)])
    with (out/"parameters.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        for key, val in [
                ("example", a.example), ("bc", a.bc),
                ("inverse_grid", nc), ("forward_grid", nf),
                ("frequencies", " ".join(f"{k:.4f}" for k in freqs)),
                ("sources_per_side", a.sources_per_side),
                ("source_width", a.source_width), ("gamma", gamma),
                ("cutoff", a.cutoff), ("retained", tsvd.retained),
                ("unknowns", ex.n_unknown), ("noise", a.noise),
                ("first_born_grid_mismatch", mismatch),
                ("nonlinear_part_of_data", nonlinear_part),
                ("seconds", round(time.time()-t0))]:
            w.writerow([key, val])
        for j, s in enumerate(tsvd.singular_values):
            pass
    np.savetxt(out/"singular_values.csv", tsvd.singular_values, delimiter=",")
    for name, v in rows:
        np.savetxt(out/(name.replace(" ", "").lower()+".csv"),
                   v.real.reshape(nc-2, nc-2), delimiter=",")
    shown = [eta, projection] + [sums[m] for m in (1, 3, 5) if m in sums]
    labels = ["true", "projection"] + [f"IBS {m}" for m in (1, 3, 5) if m in sums]
    panel(out/f"fine_{a.example}.png", shown, labels, float(eta.max()), nc)
    print((out/"summary.csv").read_text())
    print(f"total time {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
