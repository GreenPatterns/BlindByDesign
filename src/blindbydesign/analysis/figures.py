"""The three plots of the paper: which results each one reads, how to draw it, and the table of the values that it shows.

Every module figure_*.py has two functions. `plotted` returns the values of the plot as rows (graph, panel, item, value, low, high, mark). `draw` makes
the PDF and the PNG. scripts/reproduce.py compares the rows with results/reference/figures/*.csv, so a plot is checked by its values and not by eye.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable
from importlib import import_module
from pathlib import Path

from blindbydesign.analysis.reproduction import GRAPHS
from blindbydesign.paths import REFERENCE

# name in the paper -> (module, file name, result files per graph)
FIGURES = {
    "Figure 2": ("figure_dose", "figure_2_adversaries", ("trace", "dose", "attacks", "ratings", "more_search")),
    "Figure 3": (
        "figure_left",
        "figure_3_unlearning",
        ("more_chosen", "more_exact_left", "link", "utility", "ratings", "insiders"),
    ),
    "Figure 4": ("figure_nodes", "figure_4_nodes", ("more_per_user",)),
}
HEAD = ("graph", "panel", "item", "value", "low", "high", "mark")


def missing(source: Path, name: str) -> list[str]:
    """The results that a plot needs and that are not in source/analysis."""
    files = (f"{g}_{n}.json" for g in GRAPHS for n in FIGURES[name][2])
    return [f for f in files if not (source / "analysis" / f).exists()]


def values(source: Path, name: str) -> list[tuple[str, ...]]:
    """The values that a plot shows, as text. An empty cell: the plot has no interval or no mark there."""
    rows = import_module(f"blindbydesign.analysis.{FIGURES[name][0]}").plotted(source / "analysis")
    text = lambda v: "" if v is None else f"{v:.9g}" if isinstance(v, float) else str(v)
    return [tuple(text(v) for v in row) for row in rows]


def write_values(source: Path, output: Path, name: str) -> Path:
    path = output / f"{FIGURES[name][1]}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([HEAD, *values(source, name)])
    return path


def compare(source: Path, name: str) -> tuple[int, list[str]]:
    """The number of values in a plot, and the names of those that differ from the paper by more than a millionth."""
    with open(REFERENCE / "figures" / f"{FIGURES[name][1]}.csv", newline="") as f:
        paper = {tuple(r[:3]): r[3:] for r in list(csv.reader(f))[1:]}
    new = {r[:3]: r[3:] for r in values(source, name)}

    def same(a: str, b: str) -> bool:
        try:
            return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)
        except ValueError:
            return a == b

    differ = [
        k for k in paper.keys() | new.keys() if k not in paper or k not in new or not all(map(same, paper[k], new[k]))
    ]
    return sum(bool(v) for r in paper.values() for v in r[:3]), sorted(f"{name}: {', '.join(k)}" for k in differ)


def draw(source: Path, output: Path, names: Iterable[str] = (), latex: bool = False) -> list[Path]:
    """Draw the named figures (default: all) from source/analysis into `output`, each with the table of its values."""
    from blindbydesign.analysis.figure_style import Style

    known = {n.lower(): n for n in FIGURES}
    chosen = [known.get(n.lower()) for n in names] or list(FIGURES)
    if None in chosen:
        raise SystemExit(f"There are only these plots: {', '.join(FIGURES)}.")
    style, made = Style(latex), []
    for name in chosen:
        module, stem, _ = FIGURES[name]
        if gone := missing(source, name):
            raise SystemExit(
                f"{name} needs results that are not in {source}/analysis yet: {', '.join(gone)}. Run: python scripts/reproduce.py \"{name}\""
            )
        made += import_module(f"blindbydesign.analysis.{module}").draw(source / "analysis", output / stem, style)
        made.append(write_values(source, output, name))
    return made
