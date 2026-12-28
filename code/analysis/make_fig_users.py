"""Figure: the trace on distrust edges of every audited node against the number of these edges, per graph (first set, 96 splits).

    python analysis/make_fig_users.py <results folder> <output pdf>

Reads <dataset>_more_per_user.json. Filled orange markers: p < 0.05 for this node after Holm's correction over the audited nodes of the graph.
The vertical axis is linear between -10 and 10 mnat and logarithmic outside. Nodes with the same number of edges are drawn side by side.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import matplotlib as mpl

os.environ["TZ"] = "UTC"  # no local time in the properties of the PDF
time.tzset()
mpl.use("pgf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

GRAPHS = {"bitcoinotc": "BitcoinOTC", "bitcoinalpha": "BitcoinAlpha"}
INK, LIGHT, OPEN, UP = "#333333", "#8A8A8A", "#6E6E6E", "#C1500A"
WIDTH, HEIGHT = 8.45 / 2.54, 4.3 / 2.54


def beside(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Factors for x (log axis): nodes with the same x are spread over a narrow band in the order of their y, alternating left and right."""
    out = np.ones(len(x))
    for value in np.unique(x):
        same = np.flatnonzero(x == value)
        order = same[np.argsort(y[same])]
        steps = np.array([(k + 1) // 2 * (-1) ** k for k in range(len(order))]) % 5 - 2
        out[order] = 10 ** (0.028 * steps * min(1, len(order) / 5))
    return out


def main() -> None:
    folder, target = Path(sys.argv[1]), Path(sys.argv[2])
    mpl.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{libertine}\usepackage[libertine]{newtxmath}",
                         "font.family": "serif", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": LIGHT, "xtick.color": INK,
                         "ytick.color": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5})
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, HEIGHT), sharey=True, layout="constrained")
    for ax, (data, title) in zip(axes, GRAPHS.items()):
        e = json.loads((folder / f"{data}_more_per_user.json").read_text())["first_distrust"]
        y, x, p = 1000 * np.array(e["values"]), np.array(e["counts"], float), np.array(e["adjusted"])
        at, sure = x * beside(x, y), p < 0.05
        if sure.sum() != e["significant"]:
            raise ValueError("the markers do not match the stored count")
        if (y[sure] <= 0).any():
            raise ValueError("a significant trace lies below 0; the figure has no color for it")
        ax.axhline(0, color=LIGHT, lw=0.8, dashes=(4, 2), zorder=1)
        ax.scatter(at[~sure], y[~sure], s=11, facecolor="none", edgecolor=OPEN, linewidth=0.7, zorder=2)
        ax.scatter(at[sure], y[sure], s=14, facecolor=UP, edgecolor="white", linewidth=0.4, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=10, linscale=0.7)
        ax.set_xlim(0.75, 60)
        ax.set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_yticks([-100, -10, 0, 10, 100, 1000], ["$-100$", "$-10$", "0", "10", "100", "1000"])
        ax.set_title(rf"\textbf{{{title}}}", fontsize=8.5, pad=3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E6E6E6", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        print(title, "nodes", len(y), "filled", int(sure.sum()), "lowest and highest trace", y.min().round(1), y.max().round(1), "most edges", int(x.max()))
    axes[0].set_ylabel("trace (mnat per edge)")
    fig.supxlabel("number of distrust edges of the node", fontsize=8)
    fig.savefig(target)


if __name__ == "__main__":
    main()
