"""Figure: the trace on distrust edges of every audited node against the number of these edges, per graph (first set, 96 splits).

Reads <dataset>_more_per_user.json. Filled orange markers: p < 0.05 for this node after Holm's correction over the audited nodes of the graph.
The vertical axis is linear between -10 and 10 mnat and logarithmic outside. Nodes with the same number of edges are drawn side by side.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from blindbydesign.analysis.figure_style import GUIDE, LIGHT, UP, Style

GRAPHS = {"bitcoinotc": "BitcoinOTC", "bitcoinalpha": "BitcoinAlpha"}
OPEN = "#6E6E6E"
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


def plotted(folder: Path) -> list[tuple]:
    """The values of the plot: the trace of every node in mnat and its number of distrust edges; the mark says whether the trace is significant."""
    rows = []
    for data, title in GRAPHS.items():
        e = json.loads((folder / f"{data}_more_per_user.json").read_text())["first_distrust"]
        # in the order of the plot, so that the table does not say which node is which
        for k, (count, value, p) in enumerate(sorted(zip(e["counts"], e["values"], e["adjusted"]))):
            rows.append(
                (
                    title,
                    f"{count:.0f} distrust edges",
                    f"marker {k + 1}",
                    1000 * value,
                    None,
                    None,
                    "above" * (p < 0.05),
                )
            )
    return rows


def draw(folder: Path, target: Path, style: Style) -> list[Path]:
    """`folder` holds the results of the analysis; the plot goes to `target` with the endings .pdf and .png."""
    mpl.rcParams.update({"xtick.major.size": 2.5, "ytick.major.size": 2.5})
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
        title_text = style.bold(title)
        ax.set_title(title_text.pop("s"), fontsize=8.5, pad=3, **title_text)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GUIDE, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("trace (mnat per edge)")
    fig.supxlabel("number of distrust edges of the node", fontsize=8)
    return style.save(fig, target)
