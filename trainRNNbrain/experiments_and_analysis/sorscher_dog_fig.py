"""Figure of the DoG-target test (rules entry 2026-11-29_0902): active fraction and decoding error through training.

Usage: python sorscher_dog_fig.py <reads.json> <output stem>   (writes <stem>.pdf and <stem>.png; draw on the Mac)
Panels: (a) % active (M04, factor 0.05) against training step, one thin line per network, the condition mean thick;
(b) decoding error against step; (c) % active at the code's default length (100,000 steps) and at 200,000;
(d) removal at 200,000 steps: error intact, with every inactive unit removed, and with as many random units removed.
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

CONDS = ["A", "B", "C64", "C128", "D"]
LABEL = {"A": "A: DoG, 512", "B": "B: plain, 512", "C64": "C64: DoG, 64", "C128": "C128: DoG, 128",
         "D": "D: DoG, 512, noise"}
COLOR = {"A": "#257de0", "B": "#f47230", "C64": "#00b894", "C128": "#f2a600", "D": "#ee7fac"}


def series(net, key):
    """Steps (thousands) and one per-step quantity of a read network.

    Args:
        net: dict from sorscher_dog_read.read_network.  key: "frac" (% active at factor 0.05) or "err_cm".
    Returns:
        (np.ndarray steps in thousands, np.ndarray values).
    """
    st = np.array([r["step"] for r in net["steps"]]) / 1000
    if key == "frac":
        return st, np.array([100 * r["active_0.05"] / r["N"] for r in net["steps"]])
    return st, np.array([r[key] for r in net["steps"]])


def main(reads_path, stem):
    """Draw the four panels from reads.json.

    Args:
        reads_path: str.  stem: str, output path without extension.
    Returns:
        None.
    """
    with open(reads_path) as fh:
        reads = json.load(fh)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.2), gridspec_kw=dict(width_ratios=[1.4, 1.4, 1, 1]))
    for c in CONDS:
        nets = [v for k, v in reads.items() if k.split("/")[0] == c]
        for i, key in enumerate(["frac", "err_cm"]):
            curves = [series(n, key) for n in nets]
            for st, y in curves:
                ax[i].plot(st, y, color=COLOR[c], lw=0.6, alpha=0.5)
            n_min = min(len(y) for _, y in curves) if curves else 0
            if n_min:
                m = np.mean([y[:n_min] for _, y in curves], 0)
                ax[i].plot(curves[0][0][:n_min], m, color=COLOR[c], lw=2, label=LABEL[c])
                if key == "frac":
                    ax[i].annotate(c, (curves[0][0][n_min - 1], m[-1]), xytext=(4, 0), textcoords="offset points",
                                   va="center", fontsize=7)
        for j, step in enumerate([100000, 200000]):
            y = [100 * r["active_0.05"] / r["N"] for n in nets for r in n["steps"] if r["step"] == step]
            x = CONDS.index(c) + (j - 0.5) * 0.3
            ax[2].scatter([x] * len(y), y, s=16, color=COLOR[c], marker="o" if j == 0 else "s",
                          facecolors=COLOR[c] if j == 0 else "none", lw=1)
        for n in nets:
            rm = n["removal"].get("200000")
            if rm:
                x = CONDS.index(c)
                ax[3].plot([x - 0.25, x, x + 0.25], [rm["intact_cm"], rm["no_inactive_cm"], np.mean(rm["random_cm"])],
                           color=COLOR[c], marker="o", ms=3, lw=0.8)
    ax[0].set(xlabel="training step (thousands)", ylabel="% of 4,096 units active (M04)", ylim=(0, 102),
              title="a  active units through training")
    ax[0].axvline(100, color="0.6", lw=0.6, ls=":")
    ax[1].set(xlabel="training step (thousands)", ylabel="decoding error (cm)", yscale="log",
              title="b  decoding error")
    ax[1].axvline(100, color="0.6", lw=0.6, ls=":")
    ax[1].legend(frameon=False, fontsize=7)
    ax[2].set(xticks=range(len(CONDS)), xticklabels=CONDS, ylabel="% active", ylim=(0, 102),
              title="c  at 100k (filled) and 200k (open)")
    ax[3].set(xticks=range(len(CONDS)), xticklabels=CONDS, ylabel="decoding error (cm)", yscale="log",
              title="d  removal at 200k\n(intact, −inactive, −random)")
    for a in ax:
        a.grid(axis="y", color="0.9", lw=0.5)
    fig.tight_layout()
    fig.savefig(stem + ".pdf")
    fig.savefig(stem + ".png", dpi=200)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
