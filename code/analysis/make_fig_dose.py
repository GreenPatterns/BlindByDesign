"""Figure: the trace, and the success of the four adversaries, against the weight of the audited nodes' edges in the loss, for both graphs.

    python analysis/make_fig_dose.py <results folder> <output pdf>

Reads <dataset>_{trace,dose,attacks,ratings,more_search}.json. The adversaries stand in the order of what they know. An orange marker has a
95% interval above the null value (0 for the trace, 0.5 for the success), a white one does not. Markers at weight 1 are the planned tests with
all their splits, the other weights and the trace use 24 splits.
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

GRAPHS = {"bitcoinotc": ("BitcoinOTC", "o", "-", -0.07), "bitcoinalpha": ("BitcoinAlpha", "s", (0, (3, 1.6)), 0.07)}
ARMS = {"N": 1, "D3": 3, "D10": 10, "D30": 30}
PANELS = [("Stranger:", "trust partners", "attacks", "none_logit"), ("Stranger:", "distrust partners", "more_search", "none_logit"),
          ("Acquaintance:", "trust partners", "attacks", "half_logit"), ("Acquaintance:", "distrust partners", "more_search", "half_logit"),
          ("Observer:", "reads labels", "ratings", "calibrated"), ("Insider:", "detects training", "dose", "membership")]
HEADS = [("What the model holds", 0, 0), ("Adversaries who search for unknown partners", 1, 4), ("Adversaries who know all edges", 5, 6)]
INK, LIGHT, GUIDE, UP = "#333333", "#8A8A8A", "#E6E6E6", "#C1500A"
WIDTH, HEIGHT = 17.78, 4.05  # cm
TOP, BOTTOM = 1.08, 0.79  # cm above and below the panels
LEFT, FIRST, SECOND = 0.92, 2.25, 1.28  # cm: scale of the trace, width of its panel, scale of the success
GAP, WIDE_GAP = 0.12, 0.34  # cm between panels, and before the observer
LOW, HIGH = 0.477, 0.584


def series(ax: plt.Axes, points: list[dict], null: float, scale: float, marker: str, style: object, shift: float) -> None:
    """Line, 95% intervals and markers of one graph."""
    x, y = [k + shift for k in range(len(points))], [scale * r["estimate"] for r in points]
    ax.plot(x, y, color=LIGHT, lw=1, ls=style, zorder=2)
    for xx, yy, r in zip(x, y, points):
        lo, hi = (scale * v for v in r["ci"])
        above = lo > null
        if hi < null:
            raise ValueError("an interval lies below the null value; the figure has no color for it")
        edge = UP if above else INK
        ax.plot([xx, xx], [lo, hi], color=edge, lw=1.1, solid_capstyle="butt", zorder=3)
        ax.plot(xx, yy, marker=marker, ms=4.4 if marker == "o" else 4.0, mfc=UP if above else "white", mec=edge, mew=0.9, zorder=4)


def two_lines(first: str, second: str) -> str:
    """The title of a panel. The invisible letters give every line the same height, so all titles stand level."""
    return rf"\shortstack{{\vphantom{{dq}}\textbf{{{first}}}\\\vphantom{{dq}}{second}}}"


def main() -> None:
    folder, target = Path(sys.argv[1]), Path(sys.argv[2])
    # LaTeX sets the text, so the figure has the fonts of the paper; pdflatex must be on the PATH
    mpl.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{libertine}\usepackage[libertine]{newtxmath}",
                         "font.family": "serif", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": LIGHT, "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.2, "ytick.major.size": 2.2, "xtick.major.pad": 2, "ytick.major.pad": 2})
    stored = {data: {k: json.loads((folder / f"{data}_{k}.json").read_text()) for k in ("trace", "dose", "attacks", "ratings", "more_search")} for data in GRAPHS}
    for s in stored.values():
        s["dose"]["N"]["membership"] = s["trace"]["membership"]  # the planned test of the insider
    fig = plt.figure(figsize=(WIDTH / 2.54, HEIGHT / 2.54))
    height = HEIGHT - TOP - BOTTOM
    wide = (WIDTH - LEFT - FIRST - SECOND - 4 * GAP - WIDE_GAP - 0.02) / 6
    starts = [LEFT]
    for k in range(6):
        starts.append(LEFT + FIRST + SECOND if k == 0 else starts[-1] + wide + (WIDE_GAP if k == 4 else GAP))
    widths = [FIRST] + [wide] * 6
    axes = [fig.add_axes((x / WIDTH, BOTTOM / HEIGHT, w / WIDTH, height / HEIGHT)) for x, w in zip(starts, widths)]
    for ax in axes:
        ax.set_xticks(range(len(ARMS)), [f"$\\times${w}" for w in ARMS.values()], fontsize=7.4)
        ax.set_xlim(-0.45, len(ARMS) - 0.55)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GUIDE, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
    first, *rest = axes
    for data, (name, marker, style, shift) in GRAPHS.items():
        series(first, [stored[data]["dose"][a]["trace"]["all"] for a in ARMS], 0, 1000, marker, style, shift)
        first.annotate(name, *(((-0.35, 67), ), ((3.45, 6), ))[data == "bitcoinotc"], ha="left" if data == "bitcoinalpha" else "right", va="center")
        for ax, (*_, section, key) in zip(rest, PANELS):
            series(ax, [stored[data][section][a][key] for a in ARMS], 0.5, 1, marker, style, shift)
    first.set_ylim(0, 73)
    first.set_yticks([0, 20, 40, 60])
    first.set_ylabel("mnat per edge", labelpad=2)
    first.set_title(two_lines("Trace,", "all trained edges"), fontsize=8, pad=3)
    for k, (ax, (name, task, *_)) in enumerate(zip(rest, PANELS)):
        ax.set_ylim(LOW, HIGH)
        ax.set_yticks([0.48, 0.50, 0.52, 0.54, 0.56, 0.58], ["0.48", "0.50", "0.52", "0.54", "0.56", "0.58"] if k == 0 else [""] * 6)
        ax.axhline(0.5, color=INK, lw=0.9, zorder=1.5)
        ax.set_title(two_lines(name, task), fontsize=8, pad=3)
        if k:
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
    rest[0].set_ylabel("success", labelpad=2)
    rest[0].annotate("chance", (3.45, 0.5), (0, -3), textcoords="offset points", ha="right", va="top", fontsize=7.5)
    for text, a, b in HEADS:
        x0, x1 = starts[a] if a else 0.0, starts[b] + widths[b]
        fig.text((x0 + x1) / 2 / WIDTH, (HEIGHT - 0.22) / HEIGHT, rf"\textbf{{{text}}}", fontsize=8.5, ha="center", va="baseline")
        fig.add_artist(mpl.lines.Line2D([x0 / WIDTH, x1 / WIDTH], [(HEIGHT - 0.33) / HEIGHT] * 2, color=INK, lw=0.5))
    fig.text((starts[0] + WIDTH) / 2 / WIDTH, 0.15 / HEIGHT, "weight of the audited nodes' edges in the loss", ha="center", va="center")
    fig.savefig(target)


if __name__ == "__main__":
    main()
