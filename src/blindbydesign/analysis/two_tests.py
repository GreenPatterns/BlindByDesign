"""The crossed permutation test and a t test over the splits, side by side for every test of the tables.

Writes two_tests.md next to the results. The paper uses the permutation test where the models of a split are exchangeable, and the t test for
released models, where they are not. This file shows what the other test gives and lists the decisions at 5% that would change.
"""

from __future__ import annotations

from blindbydesign.analysis import paper_numbers as w
from blindbydesign.paths import RESULTS

NAMES = {"otc": "BitcoinOTC", "alp": "BitcoinAlpha"}
EDGES = {
    "trained_all": "all trained edges",
    "trained_trust": "trust edges",
    "trained_distrust": "distrust edges",
    "never_all": "later edges",
}
SEARCHES = {"leaks": "trust partners", "leaks_distrust": "distrust partners"}
HEAD = "| Test | Estimate | Permutation: interval | p | t test: interval | p |\n| --- | --- | --- | --- | --- | --- |"


def small(p: float | None) -> str:
    return "" if p is None else "<0.001" if p < 0.001 else f"{p:.3f}"


def row(label: str, r: dict | None, digits: int, scale: float) -> list[str]:
    """One crossed test; empty if the tables have a dash there."""
    if not r or "over_splits" not in r:
        return []
    t = r["over_splits"]
    return [
        f"| {label} | {w.num(r['estimate'], digits, scale)} | {w.span(r['ci'], digits, scale)} | {small(r['p'])} | {w.span(t['ci'], digits, scale)} | {small(t['p_t'])} |"
    ]


def main_tests(g: str) -> list[str]:
    lines = []
    for key, label in w.TESTS.items():
        r, digits, scale = w.tests[g][key]
        lines += row(label, r, digits, scale)
        if key in w.SECOND:
            lines += row(f"{label}, second set", w.at(w.second[g], *w.SECOND[key]), digits, scale)
    for who, (score, _) in w.SEARCH.items():
        for part, name in (("N", ""), ("second", ", second set")):
            lines += row(f"{who}, search for distrust partners{name}", w.at(w.search[g], part, score), 3, 1)
    return lines


def robust(g: str) -> list[str]:
    lines = []
    for label, key, late in w.STATISTICS:
        lines += [x for c in w.KINDS for x in row(f"{label}: {c} edges", w.at(w.trace[g], key, c), 1, w.MNAT)]
        lines += row(f"{label}: later edges", w.at(w.trace[g], late, "all"), 1, w.MNAT) if late else []
    for label, arm in w.TRAININGS:
        lines += [
            x for c in w.KINDS for x in row(f"{label}: {c} edges", w.at(w.trace[g], arm, "trained", c), 1, w.MNAT)
        ]
        lines += row(f"{label}: later edges", w.at(w.trace[g], arm, "never", "all"), 1, w.MNAT)
    return lines


def other_success(g: str) -> list[str]:
    lines = []
    for tail, name in (
        ("placebo_logit", "edge of a node that never existed"),
        ("pool", "planted in three snapshots"),
        ("grad", "gradient norm"),
    ):
        for kind in ("trust", "distrust"):
            for who in w.KIND:
                lines += row(f"{who}, search for {kind} partners, {name}", w.planted_edge(g, kind, who, tail), 3, 1)
    lines += row("observer with class centering, as planned", w.at(w.rating[g], "N", "calibrated_centred"), 3, 1)
    lines += row("insider without class centering", w.at(w.trace[g], "membership_raw"), 3, 1)
    for who in w.READINGS:
        lines += row(f"{who}, exact current graph", w.at(w.now[g], who), 3, 1)
    for who in w.KIND:
        lines += row(
            f"{who}, search for distrust partners, exact current graph",
            w.at(w.search[g], "current", who, "current"),
            3,
            1,
        )
    return lines


def families() -> dict[tuple[str, str], tuple[dict[str, dict], int, float]]:
    """Per graph and column, the tests that share one Holm correction: those of the removed trace and those of the adversaries on released models."""
    out = {}
    for g in w.GRAPHS:
        for part, name in EDGES.items():
            out[g, f"removed trace, {name}"] = (
                {w.METHODS[m]: w.at(w.chosen[g], "unlearn", "methods", m, part, "removal") for m in w.METHODS},
                1,
                w.MNAT,
            )
        for who in ("observer", "insider"):
            out[g, f"{who}, own request minus others"] = (
                {w.METHODS[m]: w.contrast(g, who, m)[0] for m in w.METHODS},
                3,
                1,
            )
        for part, name in SEARCHES.items():
            out[g, f"search for {name}, own request minus others"] = (
                {
                    f"{who}, {w.METHODS[m]}": w.at(w.chosen[g], part, "scores", f"{kind}_logit", m, "own_minus_others")
                    for who, kind in w.KIND.items()
                    for m in w.METHODS
                },
                3,
                1,
            )
    return out


def released() -> tuple[list[str], list[tuple[str, str, str]], list[str]]:
    """The rows of all families with corrected p-values, the tests whose decision changes, and one line about each of them."""
    lines, changed, words = [], [], []
    for (g, family), (tests, digits, scale) in families().items():
        if any(r is None for r in tests.values()):
            raise ValueError(f"missing: {g} {family}")
        by_t, by_permutation = (
            w.holm({k: r["p"] for k, r in tests.items()}),
            w.holm({k: r["permutation"]["p"] for k, r in tests.items()}),
        )
        lines += [
            "",
            f"**{NAMES[g]}, {family}**",
            "",
            "| Method | Estimate | t test: interval | p | Permutation: interval | p | Decision |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for k, r in tests.items():
            other = (by_t[k] < 0.05) != (by_permutation[k] < 0.05)
            lines.append(
                f"| {k} | {w.num(r['estimate'], digits, scale)} | {w.span(r['ci'], digits, scale)} | {small(by_t[k])} | {w.span(r['permutation']['ci'], digits, scale)} "
                f"| {small(by_permutation[k])} | {'**changes**' if other else 'same'} |"
            )
            if other:
                changed.append((g, family, k))
                words.append(
                    f"- {NAMES[g]}, {family}, {k}: p = {small(by_t[k])} in the t test, {small(by_permutation[k])} in the permutation test"
                )
    return lines, changed, words


def by_kind(family: str) -> bool:
    """The removed trace by kind of edge: the paper prints intervals for it and marks no decision."""
    return family.startswith("removed trace") and not family.endswith(EDGES["trained_all"])


def report() -> str:
    lines, changed, words = released()
    in_paper, not_marked = (
        [x for x, (_, family, _) in zip(words, changed) if by_kind(family) == flag] for flag in (False, True)
    )
    first = [
        ("The planned tests, the second set of nodes and the search for distrust partners", main_tests),
        ("The trace under other statistics and other training", robust),
        ("The adversaries with other inputs and scores", other_success),
    ]
    text = [
        "# Two tests for every result",
        "",
        "Written by `src/blindbydesign/analysis/two_tests.py` from the stored results. Traces are in mnat per edge, the success of an adversary is a probability or an AUC (null 0.5).",
        "The permutation test shuffles the five models within every split. The t test uses one value per split.",
        "",
        "## Decisions that change",
        "",
        "For released models, the paper uses t tests, because these models are not exchangeable. With permutation tests, these decisions at 5% (after Holm's correction) would change:",
        "",
        *in_paper,
        "",
        "For the removed trace by kind of edge, the paper prints intervals and marks no decision. There, this one would change:",
        "",
        *not_marked,
        "",
        "## 1. Models trained from scratch",
        "",
        "The paper uses the permutation test here. The p-values in this part have no correction for several tests.",
    ]
    for title, rows in first:
        for g in w.GRAPHS:
            text += ["", f"### {title}: {NAMES[g]}", "", HEAD, *rows(g)]
    return (
        "\n".join(
            [
                *text,
                "",
                "## 2. Released models",
                "",
                "All p-values in this part are corrected with Holm's method within one table.",
                *lines,
            ]
        )
        + "\n"
    )


if __name__ == "__main__":
    target = RESULTS.parent / "two_tests.md"
    target.write_text(report())
    print(f"{target.name}: {len(released()[1])} decisions change")
