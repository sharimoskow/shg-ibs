"""Figures for the manuscript from saved reconstructions.

For each example, the top row shows the true susceptibility, the projection
onto the retained singular vectors, and partial sums of the inverse Born
series.  The bottom row shows the difference between each partial sum and
the projection, on a finer color scale, which is where the effect of the
higher order terms is visible.  A third panel plots the relative error
against the order for several source strengths.

    python3 make_paper_figures.py
"""
from pathlib import Path
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from run_fine_2d import gaussian_target, piecewise_target

CMAP = LinearSegmentedColormap.from_list("div", ["#2b5c8a", "#f2f2f2", "#a8412a"])
INK = "#222222"


def load(folder, name):
    return np.loadtxt(Path(folder)/f"{name}.csv", delimiter=",")


def two_row(folder, truth, orders, out, title_scale):
    proj = load(folder, "projection")
    recs = [load(folder, f"ibs{m}") for m in orders]
    top = [truth, proj] + recs
    labels = ["true", "projection"] + [f"IBS {m}" for m in orders]
    diffs = [r - proj for r in recs]
    dmax = max(np.abs(d).max() for d in diffs)
    fig, axes = plt.subplots(2, len(top), figsize=(2.15*len(top), 4.5),
                             constrained_layout=True)
    vmax = title_scale
    for j, (ax, z, lab) in enumerate(zip(axes[0], top, labels)):
        im0 = ax.imshow(z, origin="lower", extent=(0, 1, 0, 1), cmap=CMAP,
                        vmin=-vmax, vmax=vmax)
        ax.set_title(lab, fontsize=10, color=INK)
    for ax in axes[1][:2]:
        ax.axis("off")
    for ax, d, m in zip(axes[1][2:], diffs, orders):
        im1 = ax.imshow(d, origin="lower", extent=(0, 1, 0, 1), cmap=CMAP,
                        vmin=-dmax, vmax=dmax)
        ax.set_title(f"IBS {m} $-$ projection", fontsize=9, color=INK)
    for ax in axes.ravel():
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.tick_params(labelsize=7)
    fig.colorbar(im0, ax=axes[0], shrink=0.85, pad=0.01)
    fig.colorbar(im1, ax=axes[1, 2:], shrink=0.85, pad=0.01)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def error_curves(runs, out, ylabel):
    """runs: list of (label, summary.csv path)."""
    fig, ax = plt.subplots(figsize=(4.4, 3.2), constrained_layout=True)
    colors = ["#2b5c8a", "#a8412a", "#5b8c3a"]
    markers = ["o", "s", "^"]
    for (label, path), c, mk in zip(runs, colors, markers):
        rows = list(csv.DictReader(open(path)))
        orders = [int(r["name"].split()[1]) for r in rows
                  if r["name"].startswith("IBS")]
        errs = [100*float(r["relative_l2_error"]) for r in rows
                if r["name"].startswith("IBS")]
        proj = [100*float(r["relative_l2_error"]) for r in rows
                if r["name"] == "projection"][0]
        ax.plot(orders, errs, color=c, marker=mk, lw=2, ms=6, label=label)
    ax.axhline(proj, color="#888888", lw=1, ls="--")
    ax.text(orders[0], proj, "projection", va="bottom", ha="left",
            fontsize=8, color="#555555")
    ax.set_xlabel("order $N$ of the partial sum", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_xticks(orders)
    ax.tick_params(labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    out = Path("output/paper_figures")
    out.mkdir(parents=True, exist_ok=True)
    n = 64
    g = gaussian_target(n)
    pw = piecewise_target(n)
    two_row("output/hc_gaussian_g0.5", g, (1, 3, 5, 7), out/"gaussian.png",
            float(g.max()))
    two_row("output/hc_piecewise_g0.3", pw, (1, 3, 5, 7), out/"piecewise.png",
            float(pw.max()))
    error_curves([(r"$\gamma=0.35$", "output/hc_gaussian_g0.35/summary.csv"),
                  (r"$\gamma=0.5$", "output/hc_gaussian_g0.5/summary.csv"),
                  (r"$\gamma=0.6$", "output/hc_gaussian_g0.6/summary.csv")],
                 out/"gaussian_orders.png", r"relative $L^2$ error (%)")


if __name__ == "__main__":
    main()
