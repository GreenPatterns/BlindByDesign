"""Every data-dependent number of the paper, by name, from the results of the analysis. The paper inserts these numbers as LaTeX macros.

    python -m blindbydesign.analysis.paper_numbers [<LaTeX file>]

Writes numbers.json next to the results, and the macros if a file is given. A number whose result is missing becomes "??". Traces are in
millinats (1 mnat = 0.001 nats per edge). P is the primary test, and S1 to S9 are the secondary tests with their names in docs/PLAN.md. Their
p-values are adjusted with Holm's method. The values are LaTeX, because the tables are stored as their rows; scripts/show.py prints them as text.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable, NamedTuple

from blindbydesign import config
from blindbydesign.core.world import GROUPS, SPLITS
from blindbydesign.paths import LITERATURE, RESULTS

GRAPHS = {"otc": "bitcoinotc", "alp": "bitcoinalpha"}
METHODS = {
    "finetune": "Fine-tuning",
    "flip": "Label flipping",
    "ascent": "Gradient ascent",
    "push": "Confidence push",
    "gnndelete": "GNNDelete",
    "influence": "Influence (GIF)",
}
SHORT = {"finetune": "Fine", "flip": "Flip", "ascent": "Asc", "push": "Push", "gnndelete": "Gnnd", "influence": "Infl"}
DOSES = {"N": "", "D3": "Three", "D10": "Ten", "D30": "Thirty"}
WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen".split()
TESTS = {
    "P": "All trained edges (primary test)",
    "S4": "Trust edges",
    "S3": "Distrust edges",
    "S5": "Distrust edges, trained without class weights",
    "S1": "Edges in the loss minus edges withheld from the loss",
    "S2": "Trained edges minus later edges (never trained on)",
    "S6": "Stranger finds trust partners",
    "S7": "Acquaintance finds trust partners",
    "S9": "Observer reads labels",
    "S8": "Insider detects training",
}
macros: dict[str, str] = {}


def load(name: str) -> dict:
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def at(d: object, *keys: object) -> object:
    """The value under a path of keys, or None."""
    for k in keys:
        if isinstance(d, dict):
            d = d.get(k)
        elif isinstance(d, list) and isinstance(k, int) and k < len(d):
            d = d[k]
        else:
            return None
    return d


def num(x: object, digits: int = 3, scale: float = 1.0) -> str:
    if x is None:
        return "??"
    text = f"{scale * float(x):.{digits}f}"
    return text.lstrip("-") if float(text) == 0 else text


def whole(x: object) -> str:
    return "??" if x is None else f"{int(x):,}".replace(",", "{,}")


def pvalue(p: object) -> str:
    """With the relation, for use after "p" in a formula."""
    if p is None:
        return "=??"
    return "<0.001" if p < 0.001 else f"={p:.3f}" if p < 0.0995 else f"={p:.2f}"


def span(ci: object, digits: int, scale: float = 1.0) -> str:
    return f"[{num(at(ci, 0), digits, scale)},{num(at(ci, 1), digits, scale)}]"


def put(name: str, value: str) -> None:
    if not re.fullmatch(r"[A-Za-z]+", name) or name in macros:
        raise ValueError(f"bad or repeated macro name {name}")
    macros[name] = value


def estimate(name: str, r: object, digits: int, scale: float, p: object = None) -> None:
    """\\name, \\nameCi, \\nameP, \\nameMde"""
    put(name, num(at(r, "estimate"), digits, scale))
    put(f"{name}Ci", span(at(r, "ci"), digits, scale))
    put(f"{name}P", pvalue(at(r, "p") if p is None else p))
    put(f"{name}Mde", num(at(r, "mde"), digits, scale))


def half(r: object, digits: int, scale: float = 1.0) -> str:
    """Half the width of an interval, which has to be symmetric."""
    x, low, high = at(r, "estimate"), at(r, "ci", 0), at(r, "ci", 1)
    if None in (x, low, high):
        return "??"
    if abs((x - low) - (high - x)) > 1e-9:
        raise ValueError(f"the interval is not symmetric: {r}")
    return num(high - x, digits, scale)


def with_margin(r: object, digits: int = 3, scale: float = 1.0) -> str:
    return f"${num(at(r, 'estimate'), digits, scale)}\\pm{half(r, digits, scale)}$"


class Cell(NamedTuple):
    """An estimate, half the width of its interval, and its side: significantly above (1) or below (-1) the ideal value, or significant (2) where 0 is not the ideal."""

    x: str
    half: str = ""
    side: int = 0
    bold: bool = False
    loose: bool = False  # the decimals stand outside the alignment, in a column of whole numbers


DASH = Cell("--")
NUMBER = re.compile(r"(-?\d+)(\.\d+)?")


def tested(
    r: object, p: object, digits: int, scale: float = 1.0, ideal: float = 0.0, margin: bool = True, bold: bool = False
) -> Cell:
    """Table cell of a result; p < 0.05 gives it a side."""
    x = at(r, "estimate")
    return Cell(
        num(x, digits, scale),
        half(r, digits, scale) if margin else "",
        0 if None in (x, p) or p >= 0.05 else 1 if x > ideal else -1,
        bold,
    )


def alone(r: object, digits: int, scale: float = 1.0, ideal: float = 0.0, margin: bool = True) -> Cell:
    """The same for a single test: the interval decides, and the stored p-value has to agree. A dash without a result."""
    if not r:
        return DASH
    out, p = not r["ci"][0] <= ideal <= r["ci"][1], r["p"] if r.get("p") is not None else r.get("p_t")
    if p is not None and (p < 0.05) != out:
        raise ValueError(f"the interval and the p-value disagree: {r}")
    return tested(r, 0.0 if out else 1.0, digits, scale, ideal, margin)


def widest_half(results: list) -> str:
    """The largest half-width of the 95% intervals of some success values, for the notes of the tables that print none."""
    ends = [at(r, "ci") for r in results]
    return "??" if not ends or None in ends else num(max(hi - lo for lo, hi in ends) / 2, 3)


def untested(r: object, digits: int, scale: float = 1.0, margin: bool = True) -> Cell:
    return tested(r, None, digits, scale, margin=margin)


def versus(r: object, e: object, p: object, digits: int, scale: float = 1.0, margin: bool = True) -> Cell:
    """A result with its own interval; its side comes from the comparison with exact retraining (`against_exact` in additions.py) and p."""
    if None not in (at(r, "estimate"), at(e, "value")) and abs(r["estimate"] - e["value"]) > 1e-9:
        raise ValueError(f"the comparison is about another value: {r} {e}")
    c, d = tested(r, None, digits, scale, margin=margin), at(e, "D")
    return c._replace(side=0 if None in (d, p) or p >= 0.05 else 1 if d > 0 else -1)


def neutral(c: Cell) -> Cell:
    """The same cell in the color of a change, which says nothing about good or bad."""
    return c._replace(side=2 if c.side else 0)


def hanging(c: Cell) -> Cell:
    """The same cell with its minus sign outside the column, so that the digits stay below those of positive numbers."""
    if c.x.startswith("-") and c.x != "--":
        if c.side or c.half:
            raise ValueError(f"a tile or a margin needs the sign inside: {c}")
        return Cell(rf"$\llap{{$-$}}{c.x[1:]}$")
    return c


def widest_row(columns: list, inside: bool = True) -> list[Cell]:
    """The largest half-width of the 95% intervals in every column of results; `inside`: the sign takes the place of a minus."""
    halves = [widest_half([r for r in results if r]) for results in columns]
    return [Cell(rf"${{\pm}}{h}$" if inside else rf"$\llap{{$\pm$}}{h}$") for h in halves]


def column(cells: list[Cell]) -> list[str]:
    """The cells of one column with the same width, so that decimal points and the signs of the margins stand below each other."""
    widest = lambda texts: max(texts, key=lambda t: len(t.lstrip("-")) + 1.3 * t.startswith("-"), default="")
    parts = [[NUMBER.fullmatch(t.partition(".")[0] if c.loose else t) for t in (c.x, c.half)] for c in cells]
    lead, tail, lead_h, tail_h = (
        widest([m[i] or "" for pair in parts if (m := pair[k])]) for k in (0, 1) for i in (1, 2)
    )
    out = []
    for c, (x, h) in zip(cells, parts):
        if not x:
            out.append(c.x)
            continue
        style = (lambda t: rf"\mathbf{{{t}}}") if c.bold else (lambda t: t)
        whole_, minus = x[1].replace("-", "{-}"), lead.replace("-", "{-}")
        shown = c.x.replace("-", "{-}") if c.loose else whole_
        text = style(whole_) if shown == minus else rf"\phantom{{{minus}}}\llap{{${style(shown)}$}}"
        text += style(x[2]) if x[2] else ""
        rest = tail[len(x[2] or "") :]
        if h:
            text += (
                (rf"\phantom{{{rest}}}" if rest else "")
                + r"\pm"
                + (h[0] + rf"\rlap{{${c.half[len(h[0]):]}$}}" if c.loose else c.half)
            )
            rest = "0" * (len(lead_h) - len(h[1])) + tail_h[len(h[2] or "") :]
        elif lead_h:
            rest += rf"\pm{lead_h}{tail_h}"
        text += rf"\phantom{{{rest}}}" if rest else ""
        out.append(
            {0: f"${text}$", 1: rf"\tintup{{${text}$}}", -1: rf"\tintdown{{${text}$}}", 2: rf"\tintchange{{${text}$}}"}[
                c.side
            ]
        )
    return out


def table(rows: list) -> str:
    """The rows of a table: lines to copy, or (names, cells) with the cells aligned over the rows up to the next None."""
    out, block = [], []
    for row in [*rows, None]:
        if row is not None:
            block.append(row)
            continue
        columns = [column(list(cells)) for cells in zip(*(r[1] for r in block if not isinstance(r, str)))]
        aligned = zip(*columns)
        out += [r if isinstance(r, str) else " & ".join([*r[0], *next(aligned)]) + r" \\" for r in block]
        block = []
    return "\n".join(out)


def heading(text: str, columns: int, first: bool = False) -> str:
    return ("" if first else r"\addlinespace[2pt]" + "\n") + rf"\multicolumn{{{columns}}}{{@{{}}l}}{{{text}}} \\"


def thin(columns: int) -> str:
    return rf"\addlinespace[1.5pt]\cmidrule{{1-{columns}}}\addlinespace[0.5pt]"


def star(p: object) -> str:
    return "??" if p is None else "$" + pvalue(p).lstrip("=") + "$"


def holm(p: dict[str, float | None]) -> dict[str, float | None]:
    """Holm-adjusted p-values; None for all while one is missing, because the correction needs the whole family."""
    if any(v is None for v in p.values()):
        return dict.fromkeys(p)
    out, running = {}, 0.0
    for i, (name, value) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (len(p) - i) * value))
        out[name] = running
    return out


# -- the ten planned tests ---------------------------------------------------------------------------
MNAT = 1000.0
trace = {g: load(f"{d}_trace") for g, d in GRAPHS.items()}
attack = {g: load(f"{d}_attacks") for g, d in GRAPHS.items()}
rating = {g: load(f"{d}_ratings") for g, d in GRAPHS.items()}
dose = {g: load(f"{d}_dose") for g, d in GRAPHS.items()}


def planned(g: str) -> dict[str, tuple[object, int, float]]:
    t, a, r = trace[g], attack[g], rating[g]
    return {
        "P": (at(t, "trained", "all"), 1, MNAT),
        "S1": (at(t, "control", "all", "difference"), 1, MNAT),
        "S2": (at(t, "trained_minus_never"), 1, MNAT),
        "S3": (at(t, "trained", "distrust"), 1, MNAT),
        "S4": (at(t, "trained", "trust"), 1, MNAT),
        "S5": (at(t, "arm_U", "trained", "distrust"), 1, MNAT),
        "S6": (at(a, "N", "none_logit"), 3, 1),
        "S7": (at(a, "N", "half_logit"), 3, 1),
        "S8": (at(t, "membership"), 3, 1),
        "S9": (at(r, "N", "calibrated"), 3, 1),
    }


tests = {g: planned(g) for g in GRAPHS}
primary = holm({g: at(tests[g]["P"][0], "p") for g in GRAPHS})
adjusted = {g: {"P": primary[g], **holm({k: at(v[0], "p") for k, v in tests[g].items() if k != "P"})} for g in GRAPHS}
MACRO = {
    "P": "TraceAll",
    "S1": "Held",
    "S2": "TrainedMinusLater",
    "S3": "TraceDis",
    "S4": "TraceTrust",
    "S5": "NoWeightDis",
    "S6": "Stranger",
    "S7": "Acquaint",
    "S8": "Insider",
    "S9": "Observer",
}
for g in GRAPHS:
    for key, name in MACRO.items():
        r, digits, scale = tests[g][key]
        estimate(g + name, r, digits, scale, adjusted[g][key])
        put(f"{g}{name}SplitCi", span(at(r, "over_splits", "ci"), digits, scale))
    put(f"{g}InsiderPercent", num(at(tests[g]["S8"][0], "estimate"), 1, 100))
search = {g: load(f"{d}_more_search") for g, d in GRAPHS.items()}
SEARCH = {"stranger": ("none_logit", "SearchStranger"), "acquaintance": ("half_logit", "SearchAcquaint")}
search_p = holm({(g, k): at(search[g], "p", k) for g in GRAPHS for k in SEARCH})  # four tests, one family
second = {g: load(f"{d}_newusers") for g, d in GRAPHS.items()}
control = {g: load(f"{d}_current_control") for g, d in GRAPHS.items()}
SECOND = {
    "P": ("trained", "all"),
    "S4": ("trained", "trust"),
    "S3": ("trained", "distrust"),
    "S2": ("trained_minus_never",),
    "S9": ("observer",),
    "S8": ("membership",),
}
second_p = {g: holm({k: at(second[g], *SECOND[k], "p") for k in SECOND if k != "P"}) for g in GRAPHS}
for g, p in holm({g: at(second[g], *SECOND["P"], "p") for g in GRAPHS}).items():
    second_p[g]["P"] = p
search_second_p = holm(
    {(g, k): at(search[g], "second", score, "p") for g in GRAPHS for k, (score, _) in SEARCH.items()}
)


def planned_row(number: int, key: str) -> tuple:
    cells = []
    for g in GRAPHS:
        r, digits, scale = tests[g][key]
        ideal = 0 if scale == MNAT else 0.5
        cells += [
            tested(r, adjusted[g][key], digits, scale, ideal),
            Cell(star(adjusted[g][key])),
            tested(at(second[g], *SECOND[key]), second_p[g][key], digits, scale, ideal) if key in SECOND else DASH,
        ]
    return [str(number), TESTS[key]], cells


single = lambda p: Cell(f"({star(p)}" + r"\rlap{)}")  # a p-value without correction
order = list(TESTS)
rows = [
    heading(
        r"\textbf{Trace:} how much better models fit the edges of a node that they were trained on, in mnat (thousandths of a nat) per edge (no trace: 0)",
        8,
        True,
    ),
    *(planned_row(order.index(k) + 1, k) for k in order[:6]),
    None,
    heading(
        r"\textbf{Success of an adversary} with only the node deleted from the graph: how often it picks the right one of two (chance: 0.5)",
        8,
    ),
    *(planned_row(order.index(k) + 1, k) for k in order[6:]),
]
hunts = {}
for k, (score, _) in SEARCH.items():
    hunts[k] = (
        ["+", f"{k.capitalize()} finds distrust partners"],
        [
            x
            for g in GRAPHS
            for x in (
                tested(at(search[g], "N", score), search_p[g, k], 3, ideal=0.5),
                Cell(star(search_p[g, k])),
                tested(at(search[g], "second", score), search_second_p[g, k], 3, ideal=0.5),
            )
        ],
    )
placebo_edge = lambda g, part: at(search[g], part, "none_placebo_logit")
placebo_row = (
    ["+", r"\quad the same with a node that never existed (placebo)"],
    [
        x
        for g in GRAPHS
        for x in (
            alone(placebo_edge(g, "N"), 3, ideal=0.5),
            single(at(placebo_edge(g, "N"), "p")),
            alone(placebo_edge(g, "second"), 3, ideal=0.5),
        )
    ],
)
rows += [
    hunts["stranger"],
    placebo_row,
    hunts["acquaintance"],
    heading(
        r"\textbf{Evidence about the node:} success with its whole group deleted minus success with another group deleted (no evidence: 0; stranger and acquaintance: Table~\ref{tab:released})",
        8,
    ),
]
for k, name in (("observer", "Observer reads labels"), ("insider", "Insider detects training")):
    gain = {g: at(control[g], "readings", k, "difference") for g in GRAPHS}
    rows.append((["+", name], [x for g in GRAPHS for x in (alone(gain[g], 3), single(at(gain[g], "p_t")), DASH)]))
put("RowsTests", table(rows))
for g in GRAPHS:
    put(f"{g}TraceDisMargin", half(tests[g]["S3"][0], 1, MNAT))

# -- around the trace --------------------------------------------------------------------------------
for g in GRAPHS:
    t = trace[g]
    for cls, short in (("all", "All"), ("trust", "Trust"), ("distrust", "Dis")):
        estimate(f"{g}Later{short}", at(t, "never", cls), 1, MNAT)
        put(f"{g}Base{short}", num(at(t, "base_loss", cls), 0, MNAT))
        for arm, name in (("arm_U", "NoWeight"), ("arm_L_r100", "Hundred"), ("arm_L", "HundredFifty")):
            if name + short != "NoWeightDis":
                estimate(f"{g}{name}{short}", at(t, arm, "trained", cls), 1, MNAT)
            put(f"{g}{name}Base{short}", num(at(t, arm, "base_loss", cls), 0, MNAT))
        put(f"{g}Boot{short}Ci", span(at(t, "bootstrap", cls), 1, MNAT))
        r = at(t, "trained", cls, "estimate")
        base = at(t, "base_loss", cls)
        put(f"{g}Share{short}", num(None if r is None else 100 * r / base, 0))
        plain, scale = at(t, "arm_U", "trained", cls, "estimate"), at(t, "arm_U", "base_loss", cls)
        put(f"{g}NoWeightShare{short}", num(None if None in (plain, scale) else 100 * plain / scale, 0))
    gap = at(t, "distrust_minus_trust")
    estimate(f"{g}DisMinusTrust", gap, 1, MNAT)
    put(f"{g}DisMinusTrustSplitCi", span(at(gap, "over_splits", "ci"), 1, MNAT))
    put(f"{g}DisMinusTrustBootCi", span(at(gap, "bootstrap"), 1, MNAT))
    for edges, word in (("trained", "Trained"), ("never", "Later")):
        for cls, short in (("all", "All"), ("trust", "Trust"), ("distrust", "Dis")):
            for unit in ("users", "edges"):
                put(f"{g}Count{word}{short}{unit.capitalize()}", whole(at(t, "counts", f"{edges}_{cls}", unit)))
    estimate(f"{g}HeldIn", at(t, "control", "all", "in_loss"), 1, MNAT)
    estimate(f"{g}HeldOut", at(t, "control", "all", "withheld"), 1, MNAT)
    for cls, short in (("trust", "Trust"), ("distrust", "Dis")):
        for part, name in (("difference", "Diff"), ("in_loss", "In"), ("withheld", "Out")):
            estimate(f"{g}Held{short}{name}", at(t, "control", cls, part), 1, MNAT)
    estimate(f"{g}InsiderRaw", at(t, "membership_raw"), 3, 1)
    estimate(f"{g}MarginLater", at(t, "margin_never", "all"), 1, MNAT)
    ratio = [at(t, "trained", c, "estimate") for c in ("distrust", "trust")]
    # cost: splits for 80% power at a trace of the size found, and the detectable trace of ten splits (the error falls with 1/sqrt(splits))
    main = at(t, "trained", "all")
    need = (
        None
        if at(main, "estimate") in (None, 0)
        else math.ceil(at(main, "splits") * (at(main, "mde") / abs(at(main, "estimate"))) ** 2)
    )
    put(f"{g}SplitsNeeded", whole(need))
    put(f"{g}ModelsNeeded", whole(None if need is None else 5 * need))
    put(
        f"{g}MdeTen",
        num(None if at(main, "mde") is None else at(main, "mde") * math.sqrt(at(main, "splits") / 10), 1, MNAT),
    )
    put(f"{g}DisOverTrust", num(None if None in ratio or ratio[1] == 0 else ratio[0] / ratio[1], 0))

KINDS = ("all", "trust", "distrust")
STATISTICS = [
    ("Without class centering", "raw", "raw_never"),
    ("Centered by class and degree", "degree_centred", None),
    ("Logits aligned per class", "aligned", "aligned_never"),
    ("Margin instead of the loss", "margin", "margin_never"),
]
TRAININGS = [("Without class weights (48 splits)", "arm_U"), ("150 rounds instead of 50 (16 splits)", "arm_L")]


def by_kind(name: str, key: str, late: str | None, arm: str | None = None) -> tuple:
    """The trace on all trained edges, on both kinds, and on later edges, for both graphs."""
    cells = []
    for g in GRAPHS:
        t = trace[g] if arm is None else at(trace[g], arm)
        cells += [alone(at(t, key, c), 1, MNAT) for c in KINDS] + [alone(at(t, late, "all"), 1, MNAT) if late else DASH]
    return [name], cells


rows = [
    by_kind(r"Main analysis (tests 1 to 3 in Table~\ref{tab:tests})", "trained", "never"),
    heading(r"\textbf{Other statistics}", 9),
    *(by_kind(rf"\quad {name}", key, late) for name, key, late in STATISTICS),
    heading(r"\textbf{Other training}", 9),
    *(by_kind(rf"\quad {name}", "trained", "never", arm) for name, arm in TRAININGS),
    None,
    thin(9),
    (
        ["For scale: loss without training on the node"],
        [
            Cell(num(x, 0, MNAT))
            for g in GRAPHS
            for x in (*(at(trace[g], "base_loss", c) for c in KINDS), at(trace[g], "base_loss_never", "all"))
        ],
    ),
]
put("RowsRobust", table(rows))

# -- dose and adversaries ------------------------------------------------------------------------------
for g in GRAPHS:
    for arm, word in DOSES.items():
        for cls, short in (("all", "All"), ("trust", "Trust"), ("distrust", "Dis")):
            put(
                f"{g}Dose{word or 'One'}{short}",
                num(at(dose[g], arm, "trace", cls, "estimate"), 1 if arm == "N" else 0, MNAT),
            )
        if word:
            estimate(f"{g}LinkCalibrated{word}", at(load(f"{GRAPHS[g]}_link"), "dose", arm, "calibrated"), 3, 1)
            estimate(f"{g}Stranger{word}", at(attack[g], arm, "none_logit"), 3, 1)
            estimate(f"{g}Acquaint{word}", at(attack[g], arm, "half_logit"), 3, 1)
            estimate(f"{g}Observer{word}", at(rating[g], arm, "calibrated"), 3, 1)
            estimate(f"{g}Insider{word}", at(dose[g], arm, "membership"), 3, 1)
        if arm == "D30":
            for cls, short in (("all", ""), ("trust", "Trust")):
                grown = [at(dose[g], a, "trace", cls, "estimate") for a in (arm, "N")]
                put(f"{g}DoseFactor{short}", num(None if None in grown else grown[0] / grown[1], 1))
        for key, name in (
            ("none_pool", "Pool"),
            ("none_grad", "Grad"),
            ("placebo_logit", "Placebo"),
            ("none_trained", "TrainedOnly"),
            ("half_grad", "AcquaintGrad"),
            ("placebo_none_logit", "PlaceboStranger"),
            ("none_placebo_logit", "PlaceboNone"),
            ("half_placebo_logit", "PlaceboHalf"),
        ):
            if any(key in at(attack[x], "N") for x in GRAPHS if at(attack[x], "N")):
                estimate(f"{g}{name}{word}", at(attack[g], arm, key), 3, 1)
    put(f"{g}StrangerPlainTrained", num(at(attack[g], "N", "none_logit", "plain_trained"), 3))
    put(f"{g}StrangerPlainOwn", num(at(attack[g], "N", "none_logit", "plain_own"), 3))
    put(f"{g}ObserverPlainTrained", num(at(rating[g], "N", "plain_trained", "estimate"), 3))
    put(f"{g}ObserverPlainOwn", num(at(rating[g], "N", "plain_own", "estimate"), 3))
    estimate(f"{g}ObserverPlainDiff", at(rating[g], "N", "plain_difference"), 3, 1)
    estimate(
        f"{g}ObserverCentred", at(rating[g], "N", "calibrated_centred"), 3, 1
    )  # the attack as planned (docs/PLAN.md, point 28)

# -- unlearning ----------------------------------------------------------------------------------------
PARTS = ("trained_all", "trained_trust", "trained_distrust", "never_all")
rated = {m: [] for m in ("original", "retrain", *METHODS)}  # per method, the cells of both graphs
ledger = {}  # per graph and method, kept (without its interval), removed and left for every kind of edge
chosen = {
    g: load(f"{d}_more_chosen") for g, d in GRAPHS.items()
}  # the setting that select_settings.py picked for each method, and the control
first_inside = {g: load(f"{d}_insiders") for g, d in GRAPHS.items()}
inside = {g: at(chosen[g], "insiders") or {} for g in GRAPHS}
watched = {g: at(chosen[g], "observer") or {} for g in GRAPHS}
measured = {
    g: load(f"{d}_more_exact_left") for g, d in GRAPHS.items()
}  # what exact retraining leaves, and the comparisons with it (docs/PLAN.md, point 25)
KIND_OF = {"trained_all": "all", "trained_trust": "trust", "trained_distrust": "distrust", "never_all": "later"}
for g, title in (("otc", "BitcoinOTC"), ("alp", "BitcoinAlpha")):
    d = GRAPHS[g]
    u, leak, usual, asked = at(chosen[g], "unlearn"), at(chosen[g], "leaks"), load(f"{d}_link"), load(f"{d}_requests")
    use, after = {**load(f"{d}_utility"), **{m: at(chosen[g], "utility", m) for m in METHODS}}, at(chosen[g], "link")
    first = next(iter(at(u, "methods").values()), None) if at(u, "methods") else None
    target, late = at(first, "trained_all", "trace"), at(first, "never_all", "trace")
    target_dis, target_trust = (at(first, f"trained_{c}", "trace") for c in ("distrust", "trust"))
    seen = lambda part, *keys: num(
        at(watched[g], *keys, part, "estimate") if keys else at(watched[g], part, "estimate"), 3
    )
    read = {
        "Observer": {**(at(watched[g], "left") or {}), "original": at(rating[g], "left", "original")},
        "Insider": {**(at(inside[g], "left") or {}), "original": at(first_inside[g], "left", "original")},
    }
    for model in ("original", "retrain"):  # on the splits of the unlearned models
        put(f"{g}Usual{model.capitalize()}", num(at(usual, "logit", "with_methods", model, "estimate"), 3))
    score = lambda *path: untested(at(*path), 3, margin=False)
    first_row = lambda r, k, *how, **more: versus(
        r, at(measured[g], "original", k), at(measured[g], "original", k, "p"), *how, **more
    )  # single tests
    baseline = lambda k: at(measured[g], "exact", k)
    rated["original"] += [
        score(use, "original"),
        score(usual, "logit", "with_methods", "original"),
        first_row(target, "all", 1, MNAT),
        first_row(target_dis, "distrust", 1, MNAT),
        *(first_row(at(read[k], "original"), k.lower(), 3, margin=False) for k in read),
    ]
    rated["retrain"] += [
        score(use, "retrain"),
        score(usual, "logit", "with_methods", "retrain"),
        *(untested(at(baseline(k), "left"), 1, MNAT) for k in ("all", "distrust")),
        *(untested(baseline(k.lower()), 3, margin=False) for k in read),
    ]
    whole_trace = {part: at(first, part, "trace") for part in PARTS}
    ledger[g, "original"] = [
        x
        for part, r in whole_trace.items()
        for x in (untested(r, 1, MNAT, margin=False), Cell("0"), first_row(r, KIND_OF[part], 1, MNAT))
    ]
    ledger[g, "retrain"] = [
        x
        for part in PARTS
        for x in (
            untested(at(baseline(KIND_OF[part]), "kept"), 1, MNAT, margin=False),
            untested(at(baseline(KIND_OF[part]), "T1"), 1, MNAT),
            untested(at(baseline(KIND_OF[part]), "left"), 1, MNAT),
        )
    ]
    for part, name in (
        ("trained_all", "All"),
        ("trained_trust", "Trust"),
        ("trained_distrust", "Dis"),
        ("never_all", "Later"),
    ):
        estimate(
            f"{g}Exact{name}", at(baseline(KIND_OF[part]), "left"), 1, MNAT, at(baseline(KIND_OF[part]), "left", "p_t")
        )
        estimate(
            f"{g}ExactRemoved{name}",
            at(baseline(KIND_OF[part]), "T1"),
            1,
            MNAT,
            at(baseline(KIND_OF[part]), "T1", "p_t"),
        )
    for name in read:
        estimate(f"{g}Exact{name}", baseline(name.lower()), 3, 1, at(baseline(name.lower()), "p_t"))
    lowest = min(
        (m for m in METHODS if m != "push"), key=lambda m: at(after, "logit", m, "after", "estimate") or 1
    )  # best method in the usual attack
    for name in read:
        estimate(
            f"{g}{name}LeftOriginal", at(read[name], "original"), 3, 1, at(measured[g], "original", name.lower(), "p")
        )
    put(f"{g}UnTrace", num(at(target, "estimate"), 1, MNAT))
    put(f"{g}UnTraceCi", span(at(target, "ci"), 1, MNAT))
    put(f"{g}UnTraceDis", num(at(target_dis, "estimate"), 1, MNAT))
    put(f"{g}UnTraceDisCi", span(at(target_dis, "ci"), 1, MNAT))
    put(f"{g}UtilOriginal", num(at(use, "original", "estimate"), 3))
    put(f"{g}UtilRetrain", num(at(use, "retrain", "estimate"), 3))
    put(f"{g}UtilNoWeight", num(at(use, "no_class_weights", "estimate"), 3))
    put(f"{g}UtilHundredFifty", num(at(use, "rounds_150", "estimate"), 3))
    put(f"{g}UtilEdges", whole(at(use, "edges")))
    for m, label in METHODS.items():
        e, p = at(u, "methods", m), at(u, "holm_removal", m)
        removal, left, other = (
            at(e, "trained_all", "removal"),
            at(e, "trained_all", "left"),
            at(e, "never_all", "removal"),
        )
        d_, q = (
            at(measured[g], "methods", m),
            {k: at(measured[g], "holm", k, m) for k in (*KIND_OF.values(), "observer", "insider")},
        )  # against exact retraining, after Holm's correction over the methods
        rated[m] += [
            score(use, m),
            score(after, "logit", m, "after")._replace(bold=m == lowest),
            versus(left, at(d_, "all"), q["all"], 1, MNAT),
            versus(at(e, "trained_distrust", "left"), at(d_, "distrust"), q["distrust"], 1, MNAT),
            *(versus(at(read[k], m), at(d_, k.lower()), q[k.lower()], 3, margin=False) for k in read),
        ]
        ledger[g, m] = [
            x
            for part in PARTS
            for x in (
                untested(at(e, part, "kept"), 1, MNAT, margin=False),
                untested(at(e, part, "removal"), 1, MNAT),
                versus(at(e, part, "left"), at(d_, KIND_OF[part]), at(d_, KIND_OF[part], "p"), 1, MNAT),
            )
        ]
        s = f"{g}{SHORT[m]}"
        estimate(f"{s}Removal", removal, 1, MNAT, p)
        estimate(f"{s}Kept", at(e, "trained_all", "kept"), 1, MNAT, at(e, "trained_all", "kept", "p_t"))
        estimate(f"{s}Left", left, 1, MNAT, q["all"])
        for cls, short in (("trust", "Trust"), ("distrust", "Dis")):
            estimate(f"{s}Removal{short}", at(e, f"trained_{cls}", "removal"), 1, MNAT)
            estimate(
                f"{s}Kept{short}", at(e, f"trained_{cls}", "kept"), 1, MNAT, at(e, f"trained_{cls}", "kept", "p_t")
            )
            estimate(f"{s}Left{short}", at(e, f"trained_{cls}", "left"), 1, MNAT, q[cls])
            part = [at(e, f"trained_{cls}", "left", "estimate"), at(e, f"trained_{cls}", "trace", "estimate")]
            put(f"{s}Left{short}Share", num(None if None in part else 100 * part[0] / part[1], 0))
        part = [at(left, "estimate"), at(target, "estimate")]
        put(f"{s}LeftShare", num(None if None in part else 100 * part[0] / part[1], 0))
        estimate(f"{s}LaterLeft", at(e, "never_all", "left"), 1, MNAT, q["later"])
        for name in read:
            estimate(f"{s}{name}Left", at(read[name], m), 3, 1, q[name.lower()])
        estimate(f"{s}LaterRemoval", other, 1, MNAT)
        put(f"{s}Util", num(at(use, m, "estimate"), 3))
        put(f"{s}Usual", num(at(after, "logit", m, "after", "estimate"), 3))
        share = [at(removal, "estimate"), at(target, "estimate")]
        put(f"{s}Share", num(None if None in share else 100 * share[0] / share[1], 0))
        ob = at(watched[g], m, "own_minus_others")
        estimate(f"{s}Observer", ob, 3, 1, at(watched[g], "holm", m))
        put(f"{s}ObserverOwn", seen("own", m))
        put(f"{s}ObserverOthers", seen("others", m))
        for key, name in (("none_logit", "Stranger"), ("half_logit", "Acquaint")):
            estimate(f"{s}{name}", at(leak, "scores", key, m, "own_minus_others"), 3, 1, at(leak, "holm", f"{key}:{m}"))
            put(f"{s}{name}Own", num(at(leak, "scores", key, m, "own", "estimate"), 3))
            put(f"{s}{name}Others", num(at(leak, "scores", key, m, "others", "estimate"), 3))
    put(f"{g}ObserverOriginal", seen("original"))
    for steps, name in (("0", "Zero"), ("1", "One")):
        put(f"{g}AscSteps{name}", whole(at(asked, "ascent_steps", steps)))
    put(f"{g}Requests", whole(at(asked, "requests")))
    put(f"{g}GnndReach", num(at(chosen[g], "reach", "mean"), 0, 100))
    put(f"{g}GnndReachDeleted", num(at(chosen[g], "reach", "deleted"), 0, 100))
    for key, name in (("none_logit", "Stranger"), ("half_logit", "Acquaint")):
        put(f"{g}{name}Original", num(at(leak, "scores", key, "original", "estimate"), 3))
    for key, name in (("trained", "Trained"), ("retrain", "Retrain"), ("original", "Original")):
        put(f"{g}Link{name}", num(at(usual, "logit", key, "estimate"), 3))
    estimate(f"{g}LinkDiff", at(usual, "logit", "trained_minus_retrain"), 4, 1)
    estimate(f"{g}LinkCalibrated", at(usual, "calibrated"), 3, 1)
    for part, short in (
        ("control", "Other"),
        ("difference", "OtherDiff"),
    ):  # on the current graph of another group, and the difference
        r = at(usual, "next_group", part)
        estimate(f"{g}Link{short}", r, 3, 1, at(r, "p_t"))
    put(f"{g}LinkProbTrained", num(at(usual, "probability", "trained", "estimate"), 3))
    put(f"{g}LinkProbRetrain", num(at(usual, "probability", "retrain", "estimate"), 3))
    put(f"{g}LinkDegree", num(at(usual, "degree"), 3))
    put(
        f"{g}LinkChange",
        "??"
        if at(usual, "largest_change_between_users") is None
        else f"{at(usual, 'largest_change_between_users'):.0e}",
    )
    put(f"{g}LinkSpread", num(at(usual, "median_spread"), 1))
    c = load(f"{d}_central")
    for part, short in (("all", ""), ("held_out", "HeldOut"), ("trained", "Trained"), ("earlier_one", "Earlier")):
        for model in ("one", "four"):
            if (part, model) != ("earlier_one", "four"):
                put(f"{g}Central{model.capitalize()}{short}", num(at(c, part, model, "estimate"), 3))
        put(f"{g}CentralEdges{short}", whole(at(c, part, "edges")))
    put(f"{g}CentralDiffHeldOut", num(at(c, "held_out", "one_minus_four", "estimate"), 3))
    put(f"{g}CentralDiffHeldOutCi", span(at(c, "held_out", "one_minus_four", "ci"), 3))
    for n, word in ((5, "Five"), (9, "Nine"), (20, "Twenty")):
        for part, short in (("held_out", "HeldOut"), ("trained", "Trained")):
            put(f"{g}Central{word}{short}", num(at(c, part, f"one_r{n}", "estimate"), 3))
            for other, name in (("minus_four", "MinusFour"), ("minus_50_rounds", "MinusFifty")):
                put(f"{g}Central{word}{short}{name}", num(at(c, part, f"one_r{n}", other, "estimate"), 3))
                put(f"{g}Central{word}{short}{name}Ci", span(at(c, part, f"one_r{n}", other, "ci"), 3))
    for name, r in (
        ("Usual", at(usual, "logit", "original_minus_retrain")),
        ("UsualOwn", at(usual, "logit", "trained_minus_retrain")),
        ("Observer", at(rating[g], "N", "plain_difference")),
    ):  # in points of AUC
        put(f"{g}{name}Range", num(at(r, "estimate"), 1, 100))
        put(f"{g}{name}RangeCi", span(at(r, "ci"), 1, 100))
RATED = [m for m in METHODS if m != "push"]
put(
    "ratedHalfMax",
    widest_half(
        [
            at(e, m)
            for g in GRAPHS
            for e in (
                {**(at(watched[g], "left") or {}), "original": at(rating[g], "left", "original")},
                {**(at(inside[g], "left") or {}), "original": at(first_inside[g], "left", "original")},
            )
            for m in ("original", *METHODS)
        ]
    ),
)
put(
    "RowsUnlearn",
    table(
        [
            (["Original model"], rated["original"]),
            (["Exact retraining"], rated["retrain"]),
            thin(13),
            *(([METHODS[m]], rated[m]) for m in RATED),
            thin(13),
            ([METHODS["push"]], rated["push"]),
        ]
    ),
)
GAP, rows = r"\addlinespace[1.5pt]", []
for g, title in (("otc", "BitcoinOTC"), ("alp", "BitcoinAlpha")):
    rows += [
        heading(rf"\textbf{{{title}}}", 13, not rows),
        (["Original model"], ledger[g, "original"]),
        (["Exact retraining"], ledger[g, "retrain"]),
        GAP,
        *(([METHODS[m]], ledger[g, m]) for m in RATED),
        GAP,
        ([METHODS["push"]], ledger[g, "push"]),
    ]
put("RowsUnlearnMore", table(rows))

# -- all adversaries: on the retrains, without centring, on the exact current graph, and on the released models ------------
READINGS = {"stranger": "Stranger", "acquaintance": "Acquaint", "observer": "Observer", "insider": "Insider"}
now = {g: load(f"{d}_current") for g, d in GRAPHS.items()}
wrong = control
CONTROLLED = {
    **READINGS,
    "observer_centred": "ObserverCentred",
    "trace_all": "TraceAll",
    "trace_trust": "TraceTrust",
    "trace_distrust": "TraceDis",
}
for g in GRAPHS:
    for key, name in CONTROLLED.items():
        digits, scale = (1, MNAT) if key.startswith("trace") else (3, 1)
        for part in ("current", "control", "difference"):
            r = at(wrong[g], "readings", key, part)
            estimate(f"{g}Wrong{name}{part.capitalize()}", r, digits, scale, at(r, "p_t"))
    put(f"{g}WrongSplits", whole(at(wrong[g], "splits")))
    for key, name in READINGS.items():
        estimate(f"{g}Now{name}", at(now[g], key), 3, 1)
    for key, name in (("observer_centred", "ObserverCentred"), ("insider_raw", "InsiderRaw")):
        estimate(f"{g}Now{name}", at(now[g], key), 3, 1)
    estimate(f"{g}NowTrace", at(now[g], "trace", "all"), 1, MNAT)


fresh = second
for g in GRAPHS:
    f = fresh[g]
    for key, name in (("users", "Users"), ("with_edges", "WithEdges"), ("edges", "Edges"), ("splits", "Splits")):
        put(f"{g}New{name}", whole(at(f, key)))
    estimate(f"{g}NewTrace", at(f, "trained", "all"), 1, MNAT, second_p[g]["P"])
    put(f"{g}NewTraceSplitCi", span(at(f, "trained", "all", "over_splits", "ci"), 1, MNAT))
    for cls, short in (("all", "All"), ("trust", "Trust"), ("distrust", "Dis")):
        put(f"{g}NewBoot{short}Ci", span(at(f, "bootstrap", cls), 1, MNAT))
        if cls != "all":
            put(f"{g}NewCount{short}Users", whole(at(f, "counts", cls, "users")))
            put(f"{g}NewCount{short}Edges", whole(at(f, "counts", cls, "edges")))
    estimate(f"{g}NewDisMinusTrust", at(f, "distrust_minus_trust"), 1, MNAT)
    put(f"{g}NewDisMinusTrustBootCi", span(at(f, "distrust_minus_trust", "bootstrap"), 1, MNAT))
    share = [at(f, "trained", "all", "estimate"), at(f, "base_loss", "all")]
    put(f"{g}NewShare", num(None if None in share else 100 * share[0] / share[1], 0))
    for cls, short in (("trust", "Trust"), ("distrust", "Dis")):
        estimate(f"{g}New{short}", at(f, "trained", cls), 1, MNAT)
    estimate(f"{g}NewLater", at(f, "never", "all"), 1, MNAT)
    estimate(f"{g}NewTrainedMinusLater", at(f, "trained_minus_never"), 1, MNAT)
    estimate(f"{g}NewInsider", at(f, "membership"), 3, 1)
    estimate(f"{g}NewObserver", at(f, "observer"), 3, 1)


needs = []  # splits for 80% power at a trace on distrust edges of the size found, for both sets of users
for g in GRAPHS:
    for main in (at(trace[g], "trained", "distrust"), at(fresh[g], "trained", "distrust")):
        needs.append(
            None if at(main, "estimate") is None else math.ceil(main["splits"] * (main["mde"] / main["estimate"]) ** 2)
        )
put("disSplitsLo", whole(None if None in needs else min(needs)))
put("disSplitsHi", whole(None if None in needs else max(needs)))
put("disModelsLo", whole(None if None in needs else 5 * min(needs)))
put("disModelsHi", whole(None if None in needs else 5 * max(needs)))


def contrast(g: str, key: str, m: str) -> tuple[object, object]:
    """Success of an adversary on the model that unlearned the user minus its success on the others, with the Holm-adjusted p-value."""
    if key == "insider":
        return at(inside[g], m, "own_minus_others"), at(inside[g], "holm", m)
    if key == "observer":
        return at(watched[g], m, "own_minus_others"), at(watched[g], "holm", m)
    score, leak = {"stranger": "none_logit", "acquaintance": "half_logit"}[key], at(chosen[g], "leaks")
    return at(leak, "scores", score, m, "own_minus_others"), at(leak, "holm", f"{score}:{m}")


def extreme(pick: object, values: list, digits: int = 3) -> str:
    return num(None if None in values else pick(values), digits)


change = lambda keys, methods=METHODS: [
    None if (x := at(contrast(g, k, m)[0], "estimate")) is None else abs(x)
    for g in GRAPHS
    for k in keys
    for m in methods
]
put("observerLargestDrop", extreme(max, change(("observer",))))
put("insiderLargestDrop", extreme(max, change(("insider",))))
put(
    "plantedLargestChange", extreme(max, change(("stranger", "acquaintance"), [m for m in METHODS if m != "push"]))
)  # the control stands in Appendix G
put("plantedLargestControl", extreme(max, change(("stranger", "acquaintance"), ["push"])))
estimate(
    "otcAscHuntStranger",
    at(chosen["otc"], "leaks_distrust", "scores", "none_logit", "ascent", "own_minus_others"),
    3,
    1,
)
planted = lambda part, arm="N": [at(attack[g], arm, k, part) for g in GRAPHS for k in ("none_logit", "half_logit")]
put("plantedLowest", extreme(min, planted("estimate")))
put("plantedHighest", extreme(max, planted("estimate")))
put("plantedMdeLo", extreme(min, planted("mde")))
put("plantedMdeHi", extreme(max, planted("mde")))
put("plantedDoseHighest", extreme(max, planted("estimate", "D30")))
placebo = [at(attack[g], "N", k, "estimate") for g in GRAPHS for k in ("none_placebo_logit", "half_placebo_logit")]
put("placeboLowest", extreme(min, placebo))
put("placeboHighest", extreme(max, placebo))
gaps = []  # change on released models: the user's own planted edges against those of a user who never existed
for g, d in GRAPHS.items():
    scores = at(chosen[g], "leaks", "scores")
    for kind in ("none", "half"):
        pair = [
            [at(scores, f"{kind}_{score}", m, "own_minus_others", "estimate") for m in METHODS]
            for score in ("logit", "placebo_logit")
        ]
        gaps += [None if None in (x, y) else abs(x - y) for x, y in zip(*pair)]
put("placeboLargestGap", extreme(max, gaps))


hunted = {g: at(chosen[g], "leaks_distrust") for g in GRAPHS}
COLUMNS = [
    ("trust", "stranger"),
    ("distrust", "stranger"),
    ("trust", "acquaintance"),
    ("distrust", "acquaintance"),
    (None, "observer"),
    (None, "insider"),
]  # per graph
KIND = {"stranger": "none", "acquaintance": "half"}


def planted_edge(g: str, kind: str, who: str, tail: str) -> object:
    """Success in one of the two searches on the retrains: for trust partners (attacks) or for distrust partners (search)."""
    return at((attack if kind == "trust" else search)[g], "N", f"{KIND[who]}_{tail}")


def success(name: str, pick: Callable, ideal: float = 0.5) -> tuple:
    """Row of single tests; pick gives the result of one graph and column."""
    return [rf"\quad {name}"], [
        alone(pick(g, kind, who), 3, ideal=ideal, margin=False) for g in GRAPHS for kind, who in COLUMNS
    ]


def main_analysis(g: str, kind: str | None, who: str) -> object:
    return planted_edge(g, kind, who, "logit") if kind == "distrust" else tests[g][PLANNED[who]][0]


def searches_only(tail: str, skip: tuple = ()) -> Callable:
    return lambda g, kind, who: planted_edge(g, kind, who, tail) if kind and who not in skip else None


def centring_switched(g: str, kind: str | None, who: str) -> object:
    """The observer with centered logits, as planned (docs/PLAN.md, point 28), and the insider without centered fits."""
    return (
        None
        if kind
        else at(rating[g], "N", "calibrated_centred")
        if who == "observer"
        else at(trace[g], "membership_raw")
    )


def on_current(part: str) -> Callable:
    return (
        lambda g, kind, who: at(search[g], "current", who, part)
        if kind == "distrust"
        else at(wrong[g], "readings", who, part)
    )


def after_request(m: str) -> tuple:
    cells = []
    for g in GRAPHS:
        for kind, who in COLUMNS:
            key = f"{KIND.get(who)}_logit"
            r, p = (
                (at(hunted[g], "scores", key, m, "own_minus_others"), at(hunted[g], "holm", f"{key}:{m}"))
                if kind == "distrust"
                else contrast(g, who, m)
            )
            cells.append(neutral(tested(r, p, 3, margin=False)))
    return [rf"\quad {METHODS[m]}"], cells


PLANNED = {"stranger": "S6", "acquaintance": "S7", "observer": "S9", "insider": "S8"}
exact = {g: load(f"{d}_more_exact") for g, d in GRAPHS.items()}
without = [
    (r"Main analysis (Table~\ref{tab:tests})", main_analysis),
    ("Placebo: node that never existed", searches_only("placebo_logit")),
    ("Edge planted in three snapshots", searches_only("pool", ("acquaintance",))),
    ("Gradient norm instead of logit", searches_only("grad")),
    ("Class centering switched", centring_switched),
    ("Exact current graph: whole group deleted", on_current("current")),
    ("Graph with another group deleted", on_current("control")),
]
gain = ("Difference of these two (no evidence: 0)", on_current("difference"))
perfect = ("Exact retraining (ideal)", lambda g, kind, who: at(exact[g], f"{kind}_{who}" if kind else who))
per_column = lambda picks: [[pick(g, kind, who) for pick in picks] for g in GRAPHS for kind, who in COLUMNS]
changed = (
    lambda m: lambda g, kind, who: at(hunted[g], "scores", f"{KIND[who]}_logit", m, "own_minus_others")
    if kind == "distrust"
    else contrast(g, who, m)[0]
)
label, difference = success(*gain, 0)
ideal_label, ideal_cells = success(*perfect, 0)
WIDEST = r"\quad Widest 95\% interval"
rows = [
    heading(r"\textbf{Without unlearning:} success of the adversary (chance: 0.5)", 13, True),
    *(success(*row) for row in without),
    (label, [*map(hanging, difference)]),
    ([WIDEST], widest_row(per_column([pick for _, pick in (*without, gain)]), inside=False)),
    None,
    thin(13),
    heading(
        r"\textbf{After unlearning:} success when the node was deleted minus success when others were deleted (no change: 0)",
        13,
        True,
    ),
    (ideal_label, [*map(neutral, ideal_cells)]),
    GAP,
    *map(after_request, RATED),
    GAP,
    after_request("push"),
    ([WIDEST], widest_row(per_column([perfect[1], *map(changed, METHODS)]))),
]
put("RowsReleased", table(rows))
for m in METHODS:
    for g in GRAPHS:
        r, p = contrast(g, "insider", m)
        estimate(f"{g}{SHORT[m]}Insider", r, 3, 1, p)
shifted = []  # every success in the first part of the table against the planned reading
for g in GRAPHS:
    other = [(k, at(now[g], k)) for k in READINGS] + [
        ("observer", at(rating[g], "N", "calibrated_centred")),
        ("insider", at(trace[g], "membership_raw")),
    ]
    other += [("observer", at(now[g], "observer_centred")), ("insider", at(now[g], "insider_raw"))]
    shifted += [
        None if None in (x := at(r or {}, "estimate"), y := at(tests[g][PLANNED[k]][0], "estimate")) else abs(x - y)
        for k, r in other
    ]
put("nowLargestChange", extreme(max, shifted))

# -- published evaluations and trust models --------------------------------------------------------------
cases = load("cases")
IDEA, GNND, LETHE = (
    [(label, f"{case}_{label.replace(', ', '_')}") for label in labels]
    for case, labels in (
        ("idea", ("Cora", "CiteSeer", "PubMed")),
        ("gnndelete", ("DBLP", "PubMed")),
        ("lethe", ("Photo, easy", "Photo, hard")),
    )
)
SCORES = [
    (r"IDEA: AUC of link stealing ($\downarrow$)", "attack", "", "edge_attack", IDEA),
    (r"GNNDelete: AUC of remaining against deleted edges ($\uparrow$)", "auc", "", "edge_logit", GNND),
    (r"GNNDelete: membership ratio ($\uparrow$)", "ratio", "Ratio", None, GNND),
    (r"Lethe: AUC of link stealing ($\downarrow$)", "steal", "", "edge_cosine", LETHE),
    (None, "toggle", "Toggle", None, LETHE),
]  # the last one is in the code of the authors but not in their paper: no row
printed = json.loads((LITERATURE / "printed_scores.json").read_text())
PRINTED = {
    ("attack", "idea_Cora"): "idea_method_Cora",
    ("auc", "gnndelete_DBLP"): "gnndelete_auc_DBLP",
    ("auc", "gnndelete_PubMed"): "gnndelete_auc_PubMed",
    ("ratio", "gnndelete_DBLP"): "gnndelete_ratio_DBLP",
}


def own_method(stat: str, key: str) -> str:
    """Score of the evaluated method: in our re-run, and as its authors print it (in brackets)."""
    ours = (
        num(at(cases, f"method_{key}", "auc", "probability", "idea_with_noise", "estimate"), 3)
        if key.startswith("idea")
        else "--"
    )
    theirs = PRINTED.get((stat, key))
    if key.startswith("lethe"):
        return "--"
    return (f"${ours}$" if ours != "--" else "--") + (f" (${num(printed[theirs]['method'], 3)}$)" if theirs else "")


rows = []
for title, stat, suffix, edge, data in SCORES:
    if title:
        rows.append(
            (r"\addlinespace[2pt]" + "\n" if rows else "")
            + rf"\multicolumn{{6}}{{@{{}}l}}{{\textbf{{{title.partition(':')[0]}:}}{title.partition(':')[2]}}} \\"
        )
    for label, key in data:
        s, w = (
            at(cases, key, stat),
            at(cases, f"whole_{key}", stat),
        )  # five groups for the crossed test; the whole request for the range
        diff, e = at(s, "holders_minus_retrain"), at(cases, key, edge, "higher_under_holders") if edge else None
        if title:
            rows.append(
                " & ".join(
                    [
                        label,
                        f"${num(at(w, 'original', 'estimate'), 3)}$",
                        f"${num(at(w, 'retrain', 'estimate'), 3)}$",
                        with_margin(at(w, "range"), 4),
                        own_method(stat, key),
                        with_margin(e) if edge else "--",
                    ]
                )
                + r" \\"
            )
        name = (
            {"idea": "idea", "gnndelete": "gnnd", "lethe": "lethe"}[key.split("_")[0]]
            + "".join(x.capitalize() for x in key.split("_")[1:])
            + suffix
        )
        put(f"{name}Original", num(at(w, "original", "estimate"), 3))
        put(f"{name}Retrain", num(at(w, "retrain", "estimate"), 3))
        put(f"{name}Range", num(at(w, "range", "estimate"), 3))
        put(f"{name}RangeCi", span(at(w, "range", "ci"), 3))
        low, high = at(w, "range_of_single_splits", 0), at(w, "range_of_single_splits", 1)
        put(
            f"{name}SingleOriginal", num(None if low is None else max(0, -low), 1, 100)
        )  # largest advantage of either model in one split, in points
        put(f"{name}SingleRetrain", num(None if high is None else max(0, high), 1, 100))
        estimate(f"{name}Holders", diff, 4, 1)
        if edge:
            estimate(f"{name}Edge", e, 3, 1)
            put(f"{name}EdgePercent", num(at(e, "estimate"), 1, 100))
        if not suffix:
            put(f"{name}Splits", whole(at(cases, key, "splits")))
            put(f"{name}Forget", whole(at(cases, key, "forget_set")))
            put(f"{name}UtilOriginal", num(at(cases, f"whole_{key}", "utility", "original", "estimate"), 3))
            put(f"{name}UtilRetrain", num(at(cases, f"whole_{key}", "utility", "retrain", "estimate"), 3))
        if key.startswith("idea"):
            put(f"{name}OldGraph", num(at(cases, f"whole_{key}", "original_on_original_graph", "estimate"), 3))
            put(f"{name}GraphEffect", num(at(cases, f"whole_{key}", "effect_of_the_graph", "estimate"), 3))
            estimate(f"{name}Cosine", at(cases, key, "edge_cosine", "higher_under_holders"), 3, 1)
rows.append(
    r"\addlinespace[2pt]"
    + "\n"
    + r"\multicolumn{6}{@{}l}{\textbf{Usual link attack on our own models:} AUC ($\downarrow$)} \\"
)
for g, title in (("otc", "BitcoinOTC"), ("alp", "BitcoinAlpha")):
    r = load(f"{GRAPHS[g]}_link")
    rows.append(
        " & ".join(
            [
                title,
                *(f"${num(at(r, 'logit', k, 'estimate'), 3)}$" for k in ("original", "retrain")),
                with_margin(at(r, "logit", "original_minus_retrain"), 4),
                "--",
                "--",
            ]
        )
        + r" \\"
    )
put("RowsPublished", "\n".join(rows))
FORMS = {"probability": "Prob", "output": "Output", "log": "Log", "twice": "Twice"}
for data in ("Cora", "CiteSeer", "PubMed", "Cora_GCN"):
    r, name = at(cases, f"method_idea_{data}"), "ideaOwn" + data.replace("_GCN", "Gcn").capitalize()
    for form, word in FORMS.items():
        for model, short in (
            ("original", "Original"),
            ("retrain", "Retrain"),
            ("idea", "Exact"),
            ("idea_with_noise", "Released"),
            ("original_before", "Before"),
        ):
            put(f"{name}{word}{short}", num(at(r, "auc", form, model, "estimate"), 3))
        put(f"{name}{word}Range", num(at(r, "auc", form, "original_minus_retrain", "estimate"), 3))
    estimate(f"{name}Diff", at(r, "auc", "probability", "idea_with_noise_minus_retrain"), 3, 1)
    for model, short in (
        ("original", "Original"),
        ("retrain", "Retrain"),
        ("idea", "Exact"),
        ("idea_with_noise", "Released"),
    ):
        put(f"{name}Util{short}", num(at(r, "utility", model, "estimate"), 3))
low = [
    at(cases, f"method_idea_{d}", "auc", f, m, "estimate")
    for d in ("Cora", "Cora_GCN")
    for f in FORMS
    for m in ("original", "retrain", "idea", "idea_with_noise", "original_before")
]
put("ideaOwnLowest", extreme(min, low))
wide = [
    at(cases, f"method_idea_{d}", "auc", f, "original_minus_retrain", "estimate")
    for d in ("Cora", "CiteSeer", "PubMed", "Cora_GCN")
    for f in FORMS
]
put("ideaOwnRangeLo", extreme(min, wide))
put("ideaOwnRangeHi", extreme(max, wide))
gains = {key: at(cases, f"whole_{key}", "auc", "range", "estimate") for _, key in GNND}
for key, x in gains.items():  # points of AUC by which the exact retrain beats the original model
    put(f"gnnd{key.split('_')[1].capitalize()}Gain", num(x, 1, 100))
ranges = [
    at(cases, f"whole_{key}", stat, "range", "estimate")
    for data, stat in ((IDEA, "attack"), (GNND, "auc"), (LETHE, "steal"))
    for _, key in data
]
put("rangeMaxPoints", num(None if None in ranges else max(map(abs, ranges)), 1, 100))
put("figIdeaOriginal", num(at(cases, "whole_idea_Cora", "attack", "original", "estimate"), 3))
put("figIdeaRetrain", num(at(cases, "whole_idea_Cora", "attack", "retrain", "estimate"), 3))
story = {
    "UsualOriginal": (at(load("bitcoinotc_link"), "logit", "with_methods", "original"), 1),
    "UsualRetrain": (at(load("bitcoinotc_link"), "logit", "with_methods", "retrain"), 1),
    "UsualFine": (at(chosen["otc"], "link", "logit", "finetune", "after"), 1),
    "TraceOriginal": (at(chosen["otc"], "unlearn", "methods", "finetune", "trained_distrust", "trace"), MNAT),
    "TraceFine": (at(chosen["otc"], "unlearn", "methods", "finetune", "trained_distrust", "left"), MNAT),
    "TraceRetrain": (at(measured["otc"], "exact", "distrust", "left"), MNAT),
}
for name, (r, scale) in story.items():  # places of the markers and ends of the intervals in Fig. 1
    for part, x in (("", at(r, "estimate")), ("Lo", at(r, "ci", 0)), ("Hi", at(r, "ci", 1))):
        put(f"fig{name}{part}", num(x, 4, scale))

for g, d in GRAPHS.items():
    t = at(cases, f"trustguard_{d}")
    for cls, short in (("all", "All"), ("trust", "Trust"), ("distrust", "Dis")):
        estimate(f"{g}Tg{short}", at(t, "trace", cls), 1, MNAT)
        estimate(f"{g}TgLater{short}", at(t, "never", cls), 1, MNAT)
        put(f"{g}TgBase{short}", num(at(t, "base_loss", cls), 0, MNAT))
    estimate(f"{g}TgInsider", at(t, "membership"), 3, 1)
    put(f"{g}TgLinkOriginal", num(at(t, "link_attack", "original", "estimate"), 3))
    put(f"{g}TgLinkRetrain", num(at(t, "link_attack", "retrain", "estimate"), 3))
    estimate(f"{g}TgLinkDiff", at(t, "link_attack", "holders_minus_retrain"), 4, 1)

NETWORKS = {
    "trustguard": "TrustGuard",
    "guardian": "Guardian",
    "signedgcn": "Signed GCN",
    "idea_SGC": "IDEA, SGC",
    "idea_GCN": "IDEA, GCN",
    "gnndelete": "GNNDelete, GCN",
    "lethe": "Lethe, GCN",
}
SETS = {
    "bitcoinotc": "BitcoinOTC",
    "bitcoinalpha": "BitcoinAlpha",
    "advogato": "Advogato",
    "Cora": "Cora",
    "CiteSeer": "CiteSeer",
    "DBLP": "DBLP",
    "Photo": "Amazon Photo",
}
TRUST = ("trustguard", "guardian", "signedgcn")
blind = {(b["network"], b["dataset"]): b["deleted_users"] for b in at(cases, "blindness") or []}
small = (
    lambda x: "0"
    if x == 0
    else f"{x:.1f}"
    if x > 0.05
    else r"$%s\times10^{%d}$" % tuple(f(v) for f, v in zip((str, int), f"{x:.0e}".split("e")))
)
rows = [r"\multicolumn{6}{@{}l}{\textbf{Usual link attack on trust models}} \\"]
for (net, data), b in sorted(
    blind.items(), key=lambda kv: (list(NETWORKS).index(kv[0][0]), list(SETS).index(kv[0][1]))
):
    if net not in TRUST and len([r for r in rows if "multicolumn" in r]) == 1:
        rows.append(
            r"\addlinespace[2pt]" + "\n" + r"\multicolumn{6}{@{}l}{\textbf{Attacks of three published evaluations}} \\"
        )
    rows.append(
        f"{NETWORKS[net]} & {SETS[data]} & {b['queries']} & {whole(b['candidates'])} & {small(b['largest_difference_of_centred_scores'])} & {b['spread_of_scores']:.1f}"
        + r" \\"
    )
put("RowsBlind", "\n".join(rows))
trust = [b for (net, _), b in blind.items() if net in TRUST]
for name, pick in (("Lo", min), ("Hi", max)):
    put(f"blDeleted{name}", whole(pick((b["queries"] for b in trust), default=None)))
    put(f"blSpread{name}", num(pick((b["spread_of_scores"] for b in trust), default=None), 1))
for data in ("Cora", "CiteSeer", "PubMed"):
    put(f"ideaAlone{data.capitalize()}", num(at(cases, "isolated", data, "mean"), 0, 100))


# -- the trace per user, the withheld edges, the reversed observer, the settings of the methods, small requests, one client ------
extra = {
    (g, s): load(f"{d}_more_{s}")
    for g, d in GRAPHS.items()
    for s in ("per_user", "common", "stops", "low_rate", "reverse", "exposed", "settings", "small", "average")
}
for g in GRAPHS:
    for key, name in (("first_distrust", "Pu"), ("second_distrust", "PuNew"), ("first_trust", "PuTrust")):
        e = at(extra[g, "per_user"], key)
        for k, short in (
            ("users", "Users"),
            ("top_users", "TopUsers"),
            ("positive", "Positive"),
            ("significant", "Sig"),
        ):
            put(f"{g}{name}{short}", whole(at(e, k)))
        put(f"{g}{name}Median", num(at(e, "median"), 1, MNAT))
        put(f"{g}{name}MedianCi", span(at(e, "median_ci"), 1, MNAT))
        put(f"{g}{name}TopShare", num(at(e, "top_share"), 0, 100))
        put(f"{g}{name}Without", num(at(e, "without_top"), 1, MNAT))
        put(f"{g}{name}Halves", num(at(e, "halves"), 2))
        put(f"{g}{name}Count", num(at(e, "with_count"), 2))
        put(f"{g}{name}CountCi", span(at(e, "with_count_ci"), 2))
        for part, short in (("one", "One"), ("two_three", "Few"), ("four_up", "Many")):
            put(f"{g}{name}Mean{short}", num(at(e, "by_count", part, "mean"), 0, MNAT))
            put(f"{g}{name}Users{short}", whole(at(e, "by_count", part, "users")))
    for cls, short in (("all", "All"), ("trust", "Trust"), ("distrust", "Dis")):
        for part, name in (
            ("in_loss", "In"),
            ("in_loss_both", "InBoth"),
            ("withheld_both", "OutBoth"),
            ("withheld_only", "OutOnly"),
        ):
            if (cls, part) != ("all", "withheld_only"):  # every user with an edge out of the loss has one in it
                estimate(f"{g}Com{short}{name}", at(extra[g, "common"], cls, part), 1, MNAT)
                put(f"{g}Com{short}{name}Users", whole(at(extra[g, "common"], cls, part, "users")))
    for part, name in (("untouched", "Same"), ("changed", "Moved")):
        e = at(extra[g, "stops"], part)
        put(f"{g}Asc{name}Requests", whole(at(e, "requests")))
        put(f"{g}Asc{name}Mcc", num(at(e, "mcc"), 3))
        estimate(f"{g}Asc{name}LeftDis", at(e, "distrust", "left"), 1, MNAT, at(e, "distrust", "left", "p_t"))
    r = extra[g, "low_rate"]
    put(f"{g}LowInsider", num(at(r, "insider", "own", "estimate"), 1, 100))
    put(f"{g}LowInsiderCi", span(at(r, "insider", "own", "ci"), 1, 100))
    put(f"{g}LowObserver", num(at(r, "observer", "own", "estimate"), 1, 100))
    put(f"{g}LowObserverBoth", num(at(r, "observer", "both", "estimate"), 1, 100))
    put(f"{g}LowObserverDiffCi", span(at(r, "observer", "own_minus_both", "ci"), 2, 100))
    picked = at(chosen[g], "settings") or {}
    turns = {
        key: at(extra[g, "reverse"], "original" if key == "original" else picked.get(key, "?"))
        for key in ("original", *METHODS)
    }
    turns_p = holm(
        {m: at(turns[m], "gain_difference", "p_t") for m in METHODS}
    )  # the five methods and the control on this graph (docs/PLAN.md, point 29)
    for key, name in {"original": "Original", **{m: SHORT[m] for m in METHODS}}.items():
        r = turns[key]
        estimate(
            f"{g}Rev{name}", at(r, "gain_difference"), 1, 100, turns_p.get(key, at(r, "gain_difference", "p_t"))
        )  # points of AUC
        put(f"{g}Rev{name}Lambda", num(at(r, "lambda"), 2))
    first_flip = at(extra[g, "reverse"], "flip")
    estimate(f"{g}RevFirstFlip", at(first_flip, "gain_difference"), 1, 100, at(first_flip, "gain_difference", "p_t"))
    for who, name in (("first", "Top"), ("second", "TopNew")):
        e = at(extra[g, "exposed"], who)
        for key, short in (
            ("insider_distrust", "Insider"),
            ("insider", "InsiderAll"),
            ("observer", "Observer"),
            ("stranger_search", "Stranger"),
            ("acquaintance_search", "Acquaint"),
            ("placebo_search", "Placebo"),
        ):
            for part, end in (("top", ""), ("others", "Others")):
                put(f"{g}{name}{short}{end}", num(at(e, key, part, "estimate"), 3))
                put(f"{g}{name}{short}{end}Ci", span(at(e, key, part, "ci"), 3))
    s = search[g]
    for key, (score, name) in SEARCH.items():
        for arm, word in (
            ("N", ""),
            ("D3", "Three"),
            ("D10", "Ten"),
            ("D30", "Thirty"),
            ("L_r100", "Hundred"),
            ("L_r150", "HundredFifty"),
            ("second", "New"),
        ):
            estimate(f"{g}{name}{word}", at(s, arm, score), 3, 1, search_p[g, key] if arm == "N" else None)
        for part, short in (("current", "Now"), ("control", "NowControl"), ("difference", "NowDiff")):
            estimate(f"{g}{name}{short}", at(s, "current", key, part), 3, 1, at(s, "current", key, part, "p_t"))
    for who, name in (("none", "Stranger"), ("half", "Acquaint")):
        estimate(f"{g}Search{name}Placebo", at(s, "N", f"{who}_placebo_logit"), 3, 1)
        estimate(
            f"{g}Search{name}MinusPlacebo",
            at(s, "N", f"{who}_minus_placebo"),
            4,
            1,
            at(s, "N", f"{who}_minus_placebo", "p"),
        )
        estimate(f"{g}Search{name}PlaceboNew", at(s, "second", f"{who}_placebo_logit"), 3, 1)
    put(
        f"{g}SearchStrangerPoints",
        num(
            None if at(s, "N", "none_logit", "estimate") is None else at(s, "N", "none_logit", "estimate") - 0.5, 1, 100
        ),
    )
    e = extra[g, "average"]
    put(f"{g}AvgSplits", whole(at(e, "splits")))
    for rows_, tail in (("held_out", ""), ("trained", "Trained")):
        put(f"{g}AvgFour{tail}", num(at(e, rows_, "four", "estimate"), 3))
        for key, name in (("one", "One"), ("last10", "TenRounds"), ("last25", "Half")):
            put(f"{g}Avg{name}{tail}", num(at(e, rows_, key, "estimate"), 3))
            for part, short in (("minus_four", "MinusFour"), ("minus_last_weights", "MinusLast")):
                put(f"{g}Avg{name}{tail}{short}", num(at(e, rows_, key, part, "estimate"), 3))
                put(f"{g}Avg{name}{tail}{short}Ci", span(at(e, rows_, key, part, "ci"), 3))
    small_g = extra[g, "small"]
    for setting, name in (("plan", "First"), ("picked", "Best")):
        folder = "gnndelete_plan" if setting == "plan" else picked.get("gnndelete", "?")
        for size, word in ((1, "OneUser"), (5, "FiveUsers")):
            e = at(small_g, f"{folder}_{size}")
            put(f"{g}Small{name}{word}Mcc", num(at(e, "mcc", "estimate"), 3))
            put(f"{g}Small{name}{word}Reach", num(at(e, "reach"), 0, 100))
            for part, short in (("removed", "RemovedAll"), ("left", "LeftAll")):
                estimate(f"{g}Small{name}{word}{short}", at(e, "all", part), 1, MNAT, at(e, "all", part, "p_t"))
            for part, short in (("removed", "Removed"), ("left", "Left")):
                estimate(
                    f"{g}Small{name}{word}{short}",
                    at(e, "trained_distrust", part) or at(e, "distrust", part),
                    1,
                    MNAT,
                    at(e, "trained_distrust", part, "p_t") or at(e, "distrust", part, "p_t"),
                )
    seconds = at(load("training_time"), GRAPHS[g])
    put(f"{g}Seconds", num(at(seconds, "seconds_per_model"), 0))
    put(f"{g}CoreHours", num(at(seconds, "core_hours"), 0))
both_ways = [at(extra[g, "low_rate"], "observer", "own_minus_both", "estimate") for g in GRAPHS]
TUNING = {
    "short": r"\phantom{0}10 epochs, rate 0.005",
    "plan": r"\phantom{0}30 epochs, rate 0.005",
    "long": "100 epochs, rate 0.005",
    "slow": r"\phantom{0}30 epochs, rate 0.001",
    "fast": r"\phantom{0}30 epochs, rate 0.01",
}
SETTINGS = {  # every setting in words; "plan" is the one tried first
    "finetune": TUNING,
    "flip": TUNING,
    "ascent": {
        "plan": "rate 0.005",
        "weak": "rate 0.005, a tenth of the ascent",
        "slow": "rate 0.001",
        "step": "rate 0.005, rule after step 1",
        "slowstep": "rate 0.001, rule after step 1",
    },
    "gnndelete": {
        "plan": "rate 0.001, loss on predictions",
        "state": "rate 0.001, loss on node states",
        "statefast": "rate 0.01, loss on node states",
        "stateid": "rate 0.001, states, identity start",
        "stateidkeep": "the same, deletion weight 0.1",
    },
    "influence": {
        "10": r"\phantom{0}10 iterations",
        "30": r"\phantom{0}30 iterations",
        "plan": "100 iterations",
        "300": "300 iterations",
    },
}
ORDER = {m: tuple(variants) for m, variants in SETTINGS.items()}


def whole_mnat(r: object) -> Cell:
    """Whole mnat, or one decimal if the margin would become 0, which no estimate deserves."""
    c = untested(r, 0, MNAT)
    if c.half != "0":
        return c
    return untested(r, 1, MNAT)._replace(loose=True)


def rated_cells(
    e: object, mcc: object, removed: object, insider: object, against: object, bold: bool = False
) -> list[Cell]:
    """Utility, the removed trace, what is left over all and over distrust edges, and the insider. `against` has the comparisons with exact retraining, as single tests."""
    return [
        Cell(num(mcc, 3), bold=bold),
        removed,
        *(
            versus(at(e, f"trained_{part}", "left"), at(against, part), at(against, part, "p"), 0, MNAT)
            for part in ("all", "distrust")
        ),
        versus(insider, at(against, "insider"), at(against, "insider", "p"), 3, margin=False),
    ]


rows = [
    (
        ["Original model", "(no unlearning)"],
        [
            x
            for g in GRAPHS
            for x in rated_cells(
                {
                    f"trained_{part}": {
                        "left": at(chosen[g], "unlearn", "methods", "finetune", f"trained_{part}", "trace")
                    }
                    for part in ("all", "distrust")
                },
                at(extra[g, "settings"], "selection", "original"),
                Cell("0"),
                at(first_inside[g], "left", "original"),
                at(measured[g], "original"),
            )
        ],
    )
]
for m, variants in SETTINGS.items():
    rows += [r"\addlinespace[1.2pt]"]
    for i, (v, text) in enumerate(variants.items()):
        cells, name = [], m if v == "plan" else f"{m}_{v}"
        for g in GRAPHS:
            e = at(extra[g, "settings"], "rated", name)
            cells += rated_cells(
                at(e, "trace"),
                at(extra[g, "settings"], "selection", "methods", m, "mcc", f"{m}_{v}"),
                whole_mnat(at(e, "trace", "trained_all", "removal")),
                at(e, "insider"),
                at(measured[g], "settings", name),
                at(chosen[g], "settings", m) == name,
            )
        rows.append(([METHODS[m] if not i else "", text + (r"\smash{$^{\dagger}$}" if v == "plan" else "")], cells))
put("RowsSettings", table(rows))
put("settingsLo", WORDS[min(map(len, ORDER.values()))])
put("settingsHi", WORDS[max(map(len, ORDER.values()))])
put("settingsAll", str(sum(map(len, ORDER.values()))))
state_removal = [
    at(extra[g, "settings"], "rated", f"gnndelete_{v}", "trace", "trained_all", "removal", "estimate")
    for g in GRAPHS
    for v in ORDER["gnndelete"][1:]
]
put("gnndStateLargest", num(None if None in state_removal else max(state_removal), 1, MNAT))
for g in GRAPHS:  # what the text says about the settings
    rated_ = {
        (m, v): at(extra[g, "settings"], "rated", m if v == "plan" else f"{m}_{v}", "trace")
        for m, variants in ORDER.items()
        for v in variants
    }
    tests_ = {
        (m, v): at(measured[g], "settings", m if v == "plan" else f"{m}_{v}") for m, v in rated_
    }  # against exact retraining, single tests
    clean = [k for k, e in tests_.items() if e and all(e[part]["p"] >= 0.05 for part in ("all", "distrust"))]
    put(f"{g}SettingsClean", WORDS[len(clean)] if all(tests_.values()) else "??")
    for m, name in (("finetune", "Fine"), ("flip", "Flip")):
        put(f"{g}Set{name}FastMcc", num(at(extra[g, "settings"], "selection", "methods", m, "mcc", f"{m}_fast"), 3))
    put(
        f"{g}SetFineChosenMcc",
        num(
            at(extra[g, "settings"], "selection", "methods", "finetune", "mcc", at(chosen[g], "settings", "finetune")),
            3,
        ),
    )
    for m, name in (("finetune", "Fine"), ("flip", "Flip")):
        left = [at(e, "trained_distrust", "left", "estimate") for (method, _), e in rated_.items() if method == m]
        put(f"{g}Set{name}Lo", num(None if None in left else min(left), 0, MNAT))
        put(f"{g}Set{name}Hi", num(None if None in left else max(left), 0, MNAT))
        for part, short in (("all", ""), ("distrust", "Dis")):
            estimate(
                f"{g}Set{name}Fast{short}",
                at(rated_[m, "fast"], f"trained_{part}", "left"),
                0,
                MNAT,
                at(tests_[m, "fast"], part, "p"),
            )
            put(f"{g}Set{name}Fast{short}Half", half(at(rated_[m, "fast"], f"trained_{part}", "left"), 0, MNAT))
    utility = at(extra[g, "settings"], "selection", "methods", "ascent", "mcc") or {}
    order = sorted(utility.values())
    put(f"{g}AscentLead", num(order[-1] - order[0], 3) if order else "??")
    put(
        f"{g}SetInflLongMcc",
        num(at(extra[g, "settings"], "selection", "methods", "influence", "mcc", "influence_300"), 3),
    )


# -- paired comparisons on the chosen settings ---------------------------------------------------------------
compared = {g: load(f"{d}_more_compare") for g, d in GRAPHS.items()}
for g, d in GRAPHS.items():  # the trace after 150 rounds minus the trace after 50, on the same splits
    for part, name in (("all", "All"), ("distrust", "Dis")):
        r = at(load(f"{d}_more_longer"), "rounds_150", part)
        estimate(f"{g}Longer{name}", r, 1, MNAT, at(r, "p_t"))


def turned(r: object) -> dict:
    """The same difference with the opposite sign."""
    x, low, high = at(r, "estimate"), at(r, "ci", 0), at(r, "ci", 1)
    return {} if None in (x, low, high) else {"estimate": -x, "ci": [-high, -low], "p_t": at(r, "p_t")}


for g in GRAPHS:
    c = compared[g]
    lead = turned(at(c, "usual", "first_minus_second"))  # points of AUC by which the first method beats the second
    estimate(f"{g}UsualLead", lead, 1, 100, at(lead, "p_t"))
    order = at(c, "usual", "order") or []
    put(f"{g}UsualFirst", METHODS[order[0]].lower() if order else "??")
    put(f"{g}UsualSecond", METHODS[order[1]].lower() if order else "??")
    put(f"{g}UsualLast", METHODS[order[-1]] if order else "??")
    last_two = at(c, "usual", "pairs") or {}
    gap = (
        last_two.get(f"{order[-1]}_minus_{order[-2]}") or turned(last_two.get(f"{order[-2]}_minus_{order[-1]}"))
        if order
        else {}
    )
    estimate(f"{g}UsualLastGap", gap, 1, 100, at(gap, "p_t"))  # by how much the last method trails the one before it
    put(f"{g}UsualLeads", num(at(c, "usual", "lowest", order[0]) if order else None, 0, 100))
    closest = at(c, "left", "all", "closest_to_zero") or []
    put(f"{g}LeftClosest", METHODS[closest[0]].lower() if closest else "??")
    pairs_left = at(c, "left", "all", "pairs") or {}
    gap = (
        pairs_left.get(f"{closest[1]}_minus_{closest[0]}") or turned(pairs_left.get(f"{closest[0]}_minus_{closest[1]}"))
        if closest
        else {}
    )
    estimate(f"{g}LeftLead", gap, 1, MNAT, at(gap, "p_t"))
    for who, name in (("stranger", "Stranger"), ("acquaintance", "Acquaint")):
        e = at(c, "search", who) or {}
        estimate(f"{g}Hunt{name}Exact", at(e, "exact"), 3, 1, at(e, "exact", "p_t"))
        changes = [at(e, m, "change", "estimate") for m in METHODS if m != "push"]
        put(f"{g}Hunt{name}Lo", num(None if None in changes else min(changes), 3))
        put(f"{g}Hunt{name}Hi", num(None if None in changes else max(changes), 3))
        for m in METHODS:
            estimate(
                f"{g}Hunt{name}{SHORT[m]}", at(e, m, "change"), 3, 1, at(hunted[g], "holm", f"{KIND[who]}_logit:{m}")
            )
            estimate(f"{g}Hunt{name}{SHORT[m]}Short", at(e, m, "minus_exact"), 3, 1, at(e, m, "minus_exact", "p_t"))
    short_p = holm(
        {(who, m): at(c, "search", who, m, "minus_exact", "p_t") for who in KIND for m in METHODS}
    )  # both adversaries, the five methods and the control (docs/PLAN.md, point 29)
    for (who, m), p in short_p.items():
        put(f"{g}Hunt{'Stranger' if who == 'stranger' else 'Acquaint'}{SHORT[m]}ShortHolm", num(p, 3))
    for m in METHODS:
        r = at(c, "insider", m, "difference")
        estimate(f"{g}{SHORT[m]}InsiderGain", r, 3, 1, at(r, "p_t"))
    for who, name in (("first", "Top"), ("second", "TopNew")):
        for part, end in (("top", ""), ("others", "Others")):
            put(
                f"{g}{name}Insider{end}Percent",
                num(at(extra[g, "exposed"], who, "insider_distrust", part, "estimate"), 0, 100),
            )
    flips = [x for k, x in (at(extra[g, "settings"], "selection", "methods", "flip", "mcc") or {}).items()]
    put(f"{g}SetFlipMccLo", num(min(flips) if flips else None, 3))
    put(f"{g}SetFlipMccHi", num(max(flips) if flips else None, 3))
    x = at(search[g], "second", "none_logit", "estimate")
    put(f"{g}SearchStrangerNewPoints", num(None if x is None else x - 0.5, 1, 100))
    for part, name in (
        ("first", ""),
        ("second", "New"),
    ):  # by the direction of the distrust edge (docs/PLAN.md, point 22)
        for kind, end in (("given", "Given"), ("received", "Received"), ("given_minus_received", "GivenLead")):
            estimate(f"{g}SearchStranger{end}{name}", at(search[g], "direction", part, kind), 3, 1)
gains = [at(wrong[g], "readings", who, "difference", "estimate") for g in GRAPHS for who in ("observer", "insider")]
put("currentGainMax", num(None if None in gains else max(gains), 1, 100))
top = [at(extra[g, "exposed"], "first", "insider_distrust", "top", "estimate") for g in GRAPHS]
put("topInsiderMaxPoints", num(None if None in top else max(top) - 0.5, 0, 100))


# -- survey, Lethe's own table, design ---------------------------------------------------------------------
def fixed() -> None:
    survey = json.loads((LITERATURE / "survey.json").read_text())
    n, mark = survey["counts"], {True: "yes", False: "no", None: "?"}
    put("svRead", WORDS[n["read"]])
    infer = [
        m for m in survey["methods"] if any(k in (m["attack"] or "") for k in ("membership", "links"))
    ]  # attacks on the released model
    count = {
        "Infer": len(infer),
        "InferBoth": sum(m["on_original"] and m["on_retrain"] for m in infer),
        "InferRetrainOnly": sum(m["on_retrain"] and not m["on_original"] for m in infer),
        "InferNeither": sum(not m["on_original"] and not m["on_retrain"] for m in infer),
        "InjectedOnly": n["attack"] - len(infer),
    }
    if count["InferBoth"] + count["InferRetrainOnly"] + count["InferNeither"] != count["Infer"]:
        raise ValueError(f"the survey has a paper with the attack on the original model only: {count}")
    for key, x in count.items():
        put(f"sv{key}", WORDS[x])
        put(f"sv{key}Cap", WORDS[x].capitalize())
    put("svInferMissingCap", WORDS[count["Infer"] - count["InferBoth"]].capitalize())
    rows = []
    for m in survey["methods"]:
        kind = {"?": "not read", None: "none"}.get(m["attack"], (m["attack"] or "").replace(" data", ""))
        known = m["attack"] not in ("?", None)
        rows.append(
            " & ".join(
                [
                    m["method"],
                    m["venue"],
                    kind,
                    mark[m["on_original"]] if known else "--",
                    mark[m["on_retrain"]] if known else "--",
                ]
            )
            + r" \\"
        )
    put("RowsSurvey", "\n".join(rows))
    lethe = json.loads((LITERATURE / "lethe_table3.json").read_text())
    put("ltSettings", str(lethe["settings"]))
    put("ltGapLo", num(lethe["smallest"], 3))
    put("ltGapHi", num(lethe["largest"], 3))
    put("ltPositive", WORDS[lethe["positive"]])
    put("ltSettingsWord", WORDS[lethe["settings"]])
    put("ltWithin", WORDS[lethe["within_two_hundredths"]])
    put("ltSpread", num(max(hi - lo for net in lethe["spread_of_methods"].values() for lo, hi in net.values()), 0, 100))
    printed = json.loads(
        (LITERATURE / "printed_scores.json").read_text()
    )  # what the authors report, next to our reruns
    for key, name, scale in (
        ("gnndelete_auc_DBLP", "GnndDblp", 1),
        ("gnndelete_auc_PubMed", "GnndPubmed", 1),
        ("gnndelete_ratio_DBLP", "GnndDblpRatio", 1),
        ("lethe_hard_Photo", "LetheHard", 1),
        ("idea_Cora", "IdeaCora", 0.01),
    ):
        for model in ("original", "retrain", "method"):
            if model in printed[key]:
                put(f"printed{name}{model.capitalize()}", num(printed[key][model], 3, scale))
                if f"{model}_spread" in printed[key]:
                    put(f"printed{name}{model.capitalize()}Spread", num(printed[key][f"{model}_spread"], 3, scale))
    for key, name in (("ceu_Cora_original", "CeuOriginal"), ("ceu_Cora_retrain", "CeuRetrain")):
        put(f"printed{name}Lo", num(printed[key]["low"], 2))
        put(f"printed{name}Hi", num(printed[key]["high"], 2))
    put("printedZhaoMethod", num(printed["zhao_Alpha"]["method"], 1, 100))
    put("printedZhaoRetrain", num(printed["zhao_Alpha"]["retrain"], 1, 100))
    of_zhao, of_luo = printed["zhao_both_graphs"], printed["luo_both_graphs"]
    pairs = [
        (a, b) for g in of_zhao["method"] for a, b in zip(of_zhao["method"][g], of_zhao["retrain"][g], strict=True)
    ]
    put("printedZhaoBelow", WORDS[sum(a < b for a, b in pairs)])
    put("printedZhaoCases", WORDS[len(pairs)])
    for key, name in (("original", "Original"), ("method", "Method")):
        values = [v for row in of_luo[key].values() for v in row]
        put(f"printedLuo{name}Lo", num(min(values), 2, 0.01))
        put(f"printedLuo{name}Hi", num(max(values), 2, 0.01))
    put("printedIdeaOwn", num(printed["idea_method_Cora"]["method"], 3))
    put("printedIdeaOthersLo", num(printed["idea_method_Cora"]["others_low"], 3))
    put("printedIdeaOthersHi", num(printed["idea_method_Cora"]["others_high"], 3))
    leads = {
        num(printed[f"gnndelete_auc_{d}"]["method"] - printed[f"gnndelete_auc_{d}"]["retrain"], 0, 100)
        for d in ("DBLP", "PubMed")
    }
    if len(leads) != 1:
        raise ValueError(f"the lead of GNNDelete over the retrain differs between the graphs: {leads}")
    put("printedGnndLead", leads.pop())
    put("nSplits", str(SPLITS["N"]))
    put("nModelsMain", str(GROUPS * SPLITS["N"]))
    described = {g: load(f"{d}_describe") for g, d in GRAPHS.items()}
    put("nParameters", whole(at(described["otc"], "parameters")))
    for g, d in GRAPHS.items():
        w = described[g] or defaultdict(lambda: None)
        put(f"{g}DsUsers", whole(w["nodes"]))
        put(f"{g}DsEdges", whole(w["edges"]))
        put(f"{g}DsDistrust", num(w["distrust_share"], 0, 100))
        put(f"{g}DsAudited", whole(w["audited_users"]))
        put(f"{g}DsTrained", whole(w["audited_edges_trained"]))
        put(f"{g}DsTrainedDistrust", whole(w["audited_distrust_trained"]))
        put(f"{g}DsTrainedUsers", whole(w["users_trained"]))
        put(f"{g}DsBoth", whole(w["users_trust_and_distrust"]))
        put(f"{g}DsDisUsers", whole(w["users_distrust"]))
        put(f"{g}DsLater", whole(w["audited_edges_never"]))
        put(f"{g}DsLaterUsers", whole(w["users_never"]))
        put(f"{g}SearchUsers", whole(w["search_stranger_users"]))
        put(
            f"{g}SearchAcquaintUsers", whole(w["search_acquaintance_users"])
        )  # in the first split; the known half is drawn anew in every split
        put(f"{g}SearchPartners", whole(w["search_stranger_partners"]))
        put(f"{g}SearchPartnersGiven", whole(w["search_stranger_given"]))
        put(f"{g}SearchPartnersReceived", whole(w["search_stranger_received"]))
        put(f"{g}DsStrangerUsers", whole(w["stranger_users"]))
        put(f"{g}DsAcquaintUsers", whole(w["acquaintance_users"]))
        put(f"{g}DsWeightRatio", num(w["class_weight_ratio"], 0))
        put(f"{g}DsHighest", whole(at(w["degree"], 2)))
        put(f"shareLeave{g.capitalize()}", num(at(w["edges_leaving_with_group"], "mean"), 1, 100))
    sizes = {g: at(described[g], "group_sizes") or [] for g in GRAPHS}
    put("requestUsersLo", whole(min((n for s in sizes.values() for n in s), default=None)))
    put("requestUsersHi", whole(max((n for s in sizes.values() for n in s), default=None)))
    put("nGroupOtc", " or ".join(map(str, sizes["otc"])) or "??")
    put("nGroupAlp", " or ".join(map(str, sizes["alp"])) or "??")
    keeps = {(g, k): at(described[g], "centering_keeps", k) for g in GRAPHS for k in ("trust", "distrust")}
    put("centringKeeps", num(None if None in keeps.values() else min(keeps.values()), 1, 100))
    put("centringKeepsDisOtc", num(keeps["otc", "distrust"], 1, 100))
    put("centringKeepsDisAlp", num(keeps["alp", "distrust"], 1, 100))
    for key, name in (
        ("idea_Cora", "ideaForgetCora"),
        ("idea_CiteSeer", "ideaForgetCiteSeer"),
        ("idea_PubMed", "ideaForgetPubMed"),
    ):
        put(name, whole(at(cases, key, "forget_set")))
    for name, short in (("idea", "idea"), ("gnndelete", "gnnd"), ("lethe", "lethe")):
        counts = set(config.load("published")[name]["splits"].values())
        put(f"{short}Splits", " or ".join(map(str, sorted(counts))))


def main() -> None:
    fixed()
    (RESULTS.parent / "numbers.json").write_text(json.dumps(macros, indent=1))
    if len(sys.argv) > 1:
        lines = ["% Written by paper_numbers.py from the stored results. Do not edit."] + [
            rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()
        ]
        Path(sys.argv[1]).write_text("\n".join(lines) + "\n")
    missing = [k for k, v in macros.items() if "??" in v]
    print(f"{len(macros)} numbers, {len(missing)} without a value")


if __name__ == "__main__":
    main()
