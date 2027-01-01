"""Figure: utility, usual link attack, trace left and success of two adversaries for every unlearning method, per graph.

Reads <dataset>_{more_chosen,more_exact_left,link,utility,ratings,insiders}.json (methods in the chosen settings, 24 splits). The trace that a method
leaves is drawn as a marker with its 95% interval, everything else is printed. Solid line: exact retraining, measured with models that lack two groups
(96 splits). Dashed line: the original model. Orange: above exact retraining with p < 0.05, blue: below it with p < 0.05, white: not significant. The
test is `against_exact` in additions.py. Its p-values have Holm's correction over the methods, per graph and column; the original model has single tests.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from blindbydesign.analysis.figure_style import DOWN, GUIDE, INK, LIGHT, UP, Style

GRAPHS = {"bitcoinotc": "BitcoinOTC", "bitcoinalpha": "BitcoinAlpha"}
METHODS = {
    "finetune": "Fine-tuning",
    "flip": "Label flipping",
    "ascent": "Gradient ascent",
    "gnndelete": "GNNDelete",
    "influence": "Influence (GIF)",
    "push": "Confidence push",
}
UP_TILE, DOWN_TILE, UP_ZONE, DOWN_ZONE = "#F8DCC8", "#BCD8EF", "#FDF2EA", "#EAF3FA"
WIDTH, HEIGHT, TOP, BOTTOM, LABELS, BLOCK = (
    17.78,
    4.45,
    1.38,
    0.40,
    2.00,
    0.26,
)  # cm: page, above and below the rows, row names, between the graphs
# columns of one graph: name, second line of the head, width in cm
COLUMNS = {
    "utility": ("utility", r"(MCC $\uparrow$)", 0.95),
    "usual": ("link attack", r"(AUC $\downarrow$)", 1.27),
    "all": ("all edges", "", 1.78),
    "distrust": ("distrust edges", "", 1.78),
    "observer": ("observer", "", 1.08),
    "insider": ("insider", "", 0.90),
}
GROUPS = (
    ("Usual evaluation", "utility", "usual"),
    ("Trace left (mnat per edge)", "all", "distrust"),
    ("Success of the", "observer", "insider"),
)
ZERO = 0.53  # every zero stands at this share of its panel
RIGHT = {
    "bitcoinotc": {"all": 37.5, "distrust": 78.0},
    "bitcoinalpha": {"all": 77.0, "distrust": 565.0},
}  # right end of the axis (mnat)
TICKS = {
    "bitcoinotc": {"all": (-20, 0, 20), "distrust": (-50, 0, 50)},
    "bitcoinalpha": {"all": (-50, 0, 50), "distrust": (-400, 0, 400)},
}


def side(value: float, e: dict, p: float) -> int:
    """1 or -1 for a value that is significantly above or below that of exact retraining, else 0."""
    if abs(value - e["value"]) > 1e-9:
        raise ValueError(f"the comparison is about another value: {value} {e}")
    return 0 if p >= 0.05 else 1 if e["D"] > 0 else -1


def results(folder: Path, data: str) -> dict:
    """Per column and row: (estimate, interval or None, side, bold)."""
    chosen, measured, link, utility, ratings, insiders = (
        json.loads((folder / f"{data}_{k}.json").read_text())
        for k in ("more_chosen", "more_exact_left", "link", "utility", "ratings", "insiders")
    )
    unlearn = chosen["unlearn"]
    out = {k: {} for k in COLUMNS}
    for m in ("original", "retrain"):
        out["utility"][m] = (utility[m]["estimate"], None, 0, False)
        out["usual"][m] = (link["logit"]["with_methods"][m]["estimate"], None, 0, False)
    lowest = min(
        (m for m in METHODS if m != "push"), key=lambda m: chosen["link"]["logit"][m]["after"]["estimate"]
    )  # the best of the five in the usual attack
    for m in METHODS:
        out["utility"][m] = (chosen["utility"][m]["estimate"], None, 0, False)
        out["usual"][m] = (chosen["link"]["logit"][m]["after"]["estimate"], None, 0, m == lowest)
    exact, first, tests, holm = (measured[k] for k in ("exact", "original", "methods", "holm"))
    drawn = lambda r, where: (1000 * r["estimate"], [1000 * v for v in r["ci"]], where, False)
    for kind in ("all", "distrust"):
        r = unlearn["methods"]["finetune"][f"trained_{kind}"]["trace"]
        out[kind] = {
            "original": drawn(r, side(r["estimate"], first[kind], first[kind]["p"])),
            "retrain": drawn(exact[kind]["left"], 0),
        }
        for m in METHODS:
            r = unlearn["methods"][m][f"trained_{kind}"]["left"]
            out[kind][m] = drawn(r, side(r["estimate"], tests[m][kind], holm[kind][m]))
    for key, now, before in (
        ("observer", chosen["observer"]["left"], ratings["left"]["original"]),
        ("insider", chosen["insiders"]["left"], insiders["left"]["original"]),
    ):
        out[key] = {
            "original": (before["estimate"], None, side(before["estimate"], first[key], first[key]["p"]), False),
            "retrain": (exact[key]["estimate"], None, 0, False),
        }
        out[key].update(
            {
                m: (now[m]["estimate"], None, side(now[m]["estimate"], tests[m][key], holm[key][m]), False)
                for m in METHODS
            }
        )
    return out


def plotted(folder: Path) -> list[tuple]:
    """The values of the plot; the mark says whether a value lies significantly above or below exact retraining, and "lowest" marks the bold one."""
    names = {"original": "Original model", "retrain": "Exact retraining", **METHODS}
    return [
        (
            title,
            column,
            names[m],
            value,
            *(ci or (None, None)),
            {1: "above", -1: "below", 0: ""}[where] or "lowest" * bold,
        )
        for data, title in GRAPHS.items()
        for column, cells in results(folder, data).items()
        for m, (value, ci, where, bold) in cells.items()
    ]


def draw(folder: Path, target: Path, style: Style) -> list[Path]:
    """`folder` holds the results of the analysis; the plot goes to `target` with the endings .pdf and .png."""
    mpl.rcParams.update({"xtick.major.size": 2.2, "xtick.major.pad": 2})
    fig = plt.figure(figsize=(WIDTH / 2.54, HEIGHT / 2.54))
    # texts and lines with places in cm from the lower left corner
    write = lambda x, y, s, ha="center", **look: fig.text(
        x / WIDTH, y / HEIGHT, s, ha=ha, **{"va": "center_baseline", **look}
    )
    rule = lambda x0, x1, y, lw=0.5, color=INK: fig.add_artist(
        Line2D([x0 / WIDTH, x1 / WIDTH], [y / HEIGHT] * 2, color=color, lw=lw)
    )
    names = {"original": "Original model", "retrain": "Exact retraining", **METHODS}
    row = {m: -k - 0.30 * (k > 1) - 0.30 * (m == "push") for k, m in enumerate(names)}
    low, high, height = min(row.values()) - 0.60, 0.60, HEIGHT - TOP - BOTTOM
    level = {m: BOTTOM + height * (y - low) / (high - low) for m, y in row.items()}
    for m, name in names.items():
        write(0, level[m], name, ha="left")
    block = sum(w for *_, w in COLUMNS.values())
    for i, (data, title) in enumerate(GRAPHS.items()):
        cells, start = results(folder, data), LABELS + i * (block + BLOCK)
        left = {}
        x = start
        for key, (*_, wide) in COLUMNS.items():
            left[key], x = x, x + wide
        write(start + block / 2, HEIGHT - 0.14, **style.bold(title), fontsize=8.5)
        rule(start, start + block, HEIGHT - 0.34)
        for text, a, b in GROUPS:
            x0, x1 = left[a], left[b] + COLUMNS[b][2]
            write((x0 + x1) / 2, HEIGHT - 0.55, text)
            rule(x0 + 0.05, x1 - 0.05, HEIGHT - 0.73, color=LIGHT)
        for key, (first, second, wide) in COLUMNS.items():
            center = left[key] + wide / 2
            write(center, HEIGHT - 0.92, first, fontsize=7.6)
            if second:
                write(center, HEIGHT - 1.22, second, fontsize=7.4)
            if key not in ("all", "distrust"):
                for m, (value, _, where, bold) in cells[key].items():
                    text = f"{value:.3f}"
                    if where:
                        fig.add_artist(
                            Rectangle(
                                ((center - 0.36) / WIDTH, (level[m] - 0.135) / HEIGHT),
                                0.72 / WIDTH,
                                0.27 / HEIGHT,
                                fc=UP_TILE if where > 0 else DOWN_TILE,
                                ec="none",
                                transform=fig.transFigure,
                            )
                        )
                    write(center - 0.29, level[m], **(style.bold(text) if bold else {"s": text}), ha="left")
                continue
            ax = fig.add_axes(((left[key] + 0.08) / WIDTH, BOTTOM / HEIGHT, (wide - 0.16) / WIDTH, height / HEIGHT))
            right = RIGHT[data][key]
            a, ideal = -right * ZERO / (1 - ZERO), cells[key]["retrain"][0]
            ax.axvspan(a, ideal, color=DOWN_ZONE, lw=0, zorder=0)
            ax.axvspan(ideal, right, color=UP_ZONE, lw=0, zorder=0)
            for m, (value, ci, where, _) in cells[key].items():
                y, edge = row[m], {1: UP, -1: DOWN, 0: INK}[where]
                ax.axhline(y, color=GUIDE, lw=0.5, zorder=1)
                if m == "retrain":  # the measured baseline
                    ax.plot(ci, [y, y], color=INK, lw=1.2, solid_capstyle="butt", zorder=3)
                    ax.plot(value, y, marker="D", ms=4.4, mfc=INK, mec=INK, zorder=4)
                elif ci[1] < a:  # too far to the left for this axis: an arrow and the value
                    ax.annotate(
                        "",
                        (a, y),
                        (a + 0.055 * (right - a), y),
                        arrowprops={
                            "arrowstyle": "-|>,head_length=0.28,head_width=0.13",
                            "color": edge,
                            "lw": 1.2,
                            "shrinkA": 0,
                            "shrinkB": 0,
                        },
                        zorder=5,
                    )
                    ax.annotate(
                        f"${value:.0f}$", (-0.028 * (right - a), y), ha="right", va="center", zorder=5, fontsize=7
                    )
                elif ci[0] < a or ci[1] > right:
                    raise ValueError(f"{data}, {key}, {m}: the interval does not fit the axis")
                else:
                    ax.plot(ci, [y, y], color=edge, lw=1.2, solid_capstyle="butt", zorder=3)
                    ax.plot(value, y, marker="o", ms=4.6, mfc=edge if where else "white", mec=edge, mew=0.9, zorder=4)
            ax.plot([ideal, ideal], [low, row["retrain"]], color=INK, lw=0.9, zorder=2)
            ax.plot([cells[key]["original"][0]] * 2, [low, row["original"]], color=INK, lw=0.7, dashes=(3, 2), zorder=2)
            ax.set_xlim(a, right)
            ax.set_ylim(low, high)
            ax.set_xticks(TICKS[data][key], [f"${t}$" for t in TICKS[data][key]])
            ax.set_yticks([])
            ax.spines[["top", "right", "left"]].set_visible(False)
            write(
                left[key] + 0.08, HEIGHT - 1.22, "too far", ha="left", fontsize=7.2, color=DOWN
            )  # the names of the two zones, in their colors
            write(left[key] + wide - 0.08, HEIGHT - 1.22, "remains", ha="right", fontsize=7.2, color=UP)
    return style.save(fig, target)
