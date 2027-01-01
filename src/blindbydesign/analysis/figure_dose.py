"""Figure: the trace, and the success of the four adversaries, against the weight of the audited nodes' edges in the loss, for both graphs.

Reads <dataset>_{trace,dose,attacks,ratings,more_search}.json. The adversaries stand in the order of what they know. An orange marker has a
95% interval above the null value (0 for the trace, 0.5 for the success), a white one does not. Markers at weight 1 are the planned tests with
all their splits, the other weights and the trace use 24 splits.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

from blindbydesign.analysis.figure_style import GUIDE, INK, LIGHT, UP, Style

GRAPHS = {"bitcoinotc": ("BitcoinOTC", "o", "-", -0.07), "bitcoinalpha": ("BitcoinAlpha", "s", (0, (3, 1.6)), 0.07)}
ARMS = {"N": 1, "D3": 3, "D10": 10, "D30": 30}
PANELS = [
    ("Stranger:", "trust partners", "attacks", "none_logit"),
    ("Stranger:", "distrust partners", "more_search", "none_logit"),
    ("Acquaintance:", "trust partners", "attacks", "half_logit"),
    ("Acquaintance:", "distrust partners", "more_search", "half_logit"),
    ("Observer:", "reads labels", "ratings", "calibrated"),
    ("Insider:", "detects training", "dose", "membership"),
]
HEADS = [
    ("What the model holds", 0, 0),
    ("Adversaries who search for unknown partners", 1, 4),
    ("Adversaries who know all edges", 5, 6),
]
WIDTH, HEIGHT = 17.78, 4.05  # cm
TOP, BOTTOM = 1.08, 0.79  # cm above and below the panels
LEFT, FIRST, SECOND = 0.92, 2.25, 1.28  # cm: scale of the trace, width of its panel, scale of the success
GAP, WIDE_GAP = 0.12, 0.34  # cm between panels, and before the observer
LOW, HIGH = 0.477, 0.584


def stored(folder: Path) -> dict[str, dict]:
    """The results behind the plot, per graph."""
    read = lambda data, k: json.loads((folder / f"{data}_{k}.json").read_text())
    out = {data: {k: read(data, k) for k in ("trace", "dose", "attacks", "ratings", "more_search")} for data in GRAPHS}
    for s in out.values():
        s["dose"]["N"]["membership"] = s["trace"]["membership"]  # the planned test of the insider
    return out


def panels(results: dict) -> list[tuple[str, float, float, list[dict]]]:
    """Name, null value, factor and points of every panel for one graph, from left to right."""
    first = ("Trace, all trained edges", 0, 1000, [results["dose"][a]["trace"]["all"] for a in ARMS])
    return [first, *((f"{who} {task}", 0.5, 1, [results[s][a][k] for a in ARMS]) for who, task, s, k in PANELS)]


def plotted(folder: Path) -> list[tuple]:
    """The values of the plot; the mark says whether the interval lies above the null value."""
    return [
        (
            title,
            panel,
            f"x{ARMS[a]}",
            scale * r["estimate"],
            *(scale * v for v in r["ci"]),
            "above" * (scale * r["ci"][0] > null),
        )
        for (title, *_), s in zip(GRAPHS.values(), stored(folder).values())
        for panel, null, scale, points in panels(s)
        for a, r in zip(ARMS, points)
    ]


def series(
    ax: plt.Axes, points: list[dict], null: float, scale: float, marker: str, style: object, shift: float
) -> None:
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
        ax.plot(
            xx,
            yy,
            marker=marker,
            ms=4.4 if marker == "o" else 4.0,
            mfc=UP if above else "white",
            mec=edge,
            mew=0.9,
            zorder=4,
        )


def draw(folder: Path, target: Path, style: Style) -> list[Path]:
    """`folder` holds the results of the analysis; the plot goes to `target` with the endings .pdf and .png."""
    mpl.rcParams.update({"xtick.major.size": 2.2, "ytick.major.size": 2.2, "xtick.major.pad": 2, "ytick.major.pad": 2})
    results = stored(folder)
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
    for data, (name, marker, dashes, shift) in GRAPHS.items():
        for ax, (_, null, scale, points) in zip(axes, panels(results[data])):
            series(ax, points, null, scale, marker, dashes, shift)
        first.annotate(
            name,
            *(((-0.35, 67),), ((3.45, 6),))[data == "bitcoinotc"],
            ha="left" if data == "bitcoinalpha" else "right",
            va="center",
        )
    first.set_ylim(0, 73)
    first.set_yticks([0, 20, 40, 60])
    first.set_ylabel("mnat per edge", labelpad=2)
    style.panel_title(first, "Trace,", "all trained edges")
    for k, (ax, (name, task, *_)) in enumerate(zip(rest, PANELS)):
        ax.set_ylim(LOW, HIGH)
        ax.set_yticks(
            [0.48, 0.50, 0.52, 0.54, 0.56, 0.58],
            ["0.48", "0.50", "0.52", "0.54", "0.56", "0.58"] if k == 0 else [""] * 6,
        )
        ax.axhline(0.5, color=INK, lw=0.9, zorder=1.5)
        style.panel_title(ax, name, task)
        if k:
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
    rest[0].set_ylabel("success", labelpad=2)
    rest[0].annotate("chance", (3.45, 0.5), (0, -3), textcoords="offset points", ha="right", va="top", fontsize=7.5)
    for text, a, b in HEADS:
        x0, x1 = starts[a] if a else 0.0, starts[b] + widths[b]
        fig.text(
            (x0 + x1) / 2 / WIDTH,
            (HEIGHT - 0.22) / HEIGHT,
            **style.bold(text),
            fontsize=8.5,
            ha="center",
            va="baseline",
        )
        fig.add_artist(mpl.lines.Line2D([x0 / WIDTH, x1 / WIDTH], [(HEIGHT - 0.33) / HEIGHT] * 2, color=INK, lw=0.5))
    fig.text(
        (starts[0] + WIDTH) / 2 / WIDTH,
        0.15 / HEIGHT,
        "weight of the audited nodes' edges in the loss",
        ha="center",
        va="center",
    )
    return style.save(fig, target)
