"""Inverse Born series for the full scalar SHG model (numerical study).

Unknowns: the linear susceptibility eta1 and the quadratic susceptibility
eta2 (both real).  The data are the boundary values of the scattered field at
the fundamental frequency and of the second harmonic field.  The data are
computed on a 128x128 grid and the inversion uses a 64x64 grid, with the same
sources and frequencies as run_fine_2d.py.

    python3 run_full_shg_2d.py --gamma 1 --eta1-amplitude 0.02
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

from src.shg_full_2d import (FullSquareSHG, FullExperiment, RealTSVD,
                             inverse_born_full)
from run_fine_2d import (interior_grid, gaussian_target, localized_flux,
                         transfer)


def eta1_target(n, amplitude, center=(0.62, 0.62), sigma=0.08):
    xx, yy = interior_grid(n)
    return amplitude*np.exp(-((xx-center[0])**2+(yy-center[1])**2)
                            / (2*sigma**2))


def rel(a, b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inverse-grid", type=int, default=64)
    p.add_argument("--forward-grid", type=int, default=128)
    p.add_argument("--kmin", type=float, default=0.75)
    p.add_argument("--kmax", type=float, default=9.5)
    p.add_argument("--frequencies", type=int, default=12)
    p.add_argument("--sources-per-side", type=int, default=5)
    p.add_argument("--source-width", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--eta1-amplitude", type=float, default=0.02)
    p.add_argument("--eta2-amplitude", type=float, default=0.1)
    p.add_argument("--cutoff", type=float, default=0.03)
    p.add_argument("--noise", type=float, default=1e-3)
    p.add_argument("--order", type=int, default=7)
    p.add_argument("--seed", type=int, default=20261016)
    p.add_argument("--output", type=Path, default=Path("output/full_shg"))
    a = p.parse_args()

    nc, nf = a.inverse_grid, a.forward_grid
    assert nf > nc and gcd(nc-1, nf-1) == 1
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    freqs = list(np.linspace(a.kmin, a.kmax, a.frequencies))
    centers = np.linspace(.1, .9, a.sources_per_side)
    specs = [(k, side, c) for k in freqs for side in range(4) for c in centers]

    eta1 = eta1_target(nc, a.eta1_amplitude).ravel()
    eta2 = gaussian_target(nc, a.eta2_amplitude).ravel()
    eta1_f = eta1_target(nf, a.eta1_amplitude).ravel()
    eta2_f = gaussian_target(nf, a.eta2_amplitude).ravel()

    models = {k: FullSquareSHG(nc, k) for k in freqs}
    ex = FullExperiment([(models[k], localized_flux(nc, s, c, a.source_width,
                                                    a.gamma))
                         for k, s, c in specs])
    print(f"{len(specs)} source-frequency pairs; assembling Gram matrices",
          flush=True)
    Ga, Gb = ex.grams()
    tsa, tsb = RealTSVD(Ga, a.cutoff), RealTSVD(Gb, a.cutoff)
    print(f"  retained {tsa.retained} (eta1) and {tsb.retained} (eta2) of "
          f"{ex.n_unknown} ({time.time()-t0:.0f}s)", flush=True)

    print(f"nonlinear data on the {nf}x{nf} grid", flush=True)
    fine = {k: FullSquareSHG(nf, k) for k in freqs}
    factors = {k: fine[k].factor_linear(eta1_f) for k in freqs}
    d1, d2, b1, b2 = [], [], [], []
    for j, (k, s, c) in enumerate(specs):
        if j % 20 == 0:
            print(f'  fine solve {j}/{len(specs)} ({time.time()-t0:.0f}s)', flush=True)
        m = fine[k]
        f = localized_flux(nf, s, c, a.source_width, a.gamma)
        u1, u2 = m.solve_full(eta1_f, eta2_f, f, factors=factors[k])
        u10, _ = m.background(f)
        d1.append(transfer((u1-u10)[m.boundary], nf, nc))
        d2.append(transfer(u2[m.boundary], nf, nc))
        # first order data on the fine grid (one solve each, no adjoints)
        f1 = m.lu1.solve(m.d1*u10*m.embed(eta1_f))
        f2 = m.lu2.solve(m.c2*u10*u10*m.embed(eta2_f))
        b1.append(transfer(f1[m.boundary], nf, nc))
        b2.append(transfer(f2[m.boundary], nf, nc))
    d1, d2, b1, b2 = map(np.array, (d1, d2, b1, b2))
    nl1 = float(np.linalg.norm(d1-b1)/np.linalg.norm(d1))
    nl2 = float(np.linalg.norm(d2-b2)/np.linalg.norm(d2))
    print(f"  nonlinear part of data: fundamental {nl1:.3f}, "
          f"second harmonic {nl2:.3f} ({time.time()-t0:.0f}s)", flush=True)
    rng = np.random.default_rng(a.seed)
    def noisy(d):
        z = rng.normal(size=d.shape) + 1j*rng.normal(size=d.shape)
        return d + a.noise*np.linalg.norm(d)/np.linalg.norm(z)*z
    d1n, d2n = noisy(d1), noisy(d2)

    print("inverse Born series", flush=True)
    sums = inverse_born_full(ex, tsa, tsb, d1n, d2n, a.order)
    pa, pb = tsa.project(eta1), tsb.project(eta2)
    with (out/"summary.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "eta1_error", "eta1_error_vs_projection",
                    "eta2_error", "eta2_error_vs_projection"])
        w.writerow(["projection", rel(pa, eta1), 0, rel(pb, eta2), 0])
        for m in sorted(sums):
            x1, x2 = sums[m]
            w.writerow([f"IBS {m}", rel(x1, eta1), rel(x1, pa),
                        rel(x2, eta2), rel(x2, pb)])
    with (out/"parameters.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        for kv in [("gamma", a.gamma), ("eta1_amplitude", a.eta1_amplitude),
                   ("eta2_amplitude", a.eta2_amplitude), ("cutoff", a.cutoff),
                   ("retained_eta1", tsa.retained),
                   ("retained_eta2", tsb.retained), ("noise", a.noise),
                   ("nonlinear_fundamental", nl1), ("nonlinear_sh", nl2),
                   ("inverse_grid", nc), ("forward_grid", nf),
                   ("seconds", round(time.time()-t0))]:
            w.writerow(kv)

    # figure: two rows (eta1, eta2), columns true / projection / IBS 1,2,3,N
    cmap = LinearSegmentedColormap.from_list(
        "div", ["#2b5c8a", "#f2f2f2", "#a8412a"])
    orders = [m for m in (1, 2, 3, a.order) if m in sums]
    cols = ["true", "projection"] + [f"IBS {m}" for m in orders]
    fig, axes = plt.subplots(2, len(cols), figsize=(2.2*len(cols), 4.6),
                             constrained_layout=True)
    for row, (true, proj, idx, lab) in enumerate(
            [(eta1, pa, 0, r"$\eta_1$"), (eta2, pb, 1, r"$\eta_2$")]):
        vmax = float(true.max())
        imgs = [true, proj] + [sums[m][idx] for m in orders]
        for j, (ax, z) in enumerate(zip(axes[row], imgs)):
            im = ax.imshow(z.reshape(nc-2, nc-2), origin="lower",
                           extent=(0, 1, 0, 1), cmap=cmap,
                           vmin=-vmax, vmax=vmax)
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.tick_params(labelsize=7)
            if row == 0:
                ax.set_title(cols[j], fontsize=10)
        axes[row][0].set_ylabel(lab, fontsize=11)
        fig.colorbar(im, ax=axes[row], shrink=0.85, pad=0.01)
    fig.savefig(out/"full_shg.png", dpi=200)
    plt.close(fig)
    print((out/"summary.csv").read_text())
    print(f"total time {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
