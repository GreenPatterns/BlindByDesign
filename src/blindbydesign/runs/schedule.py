"""All runs of the paper, as (priority, (task, arguments...)). scripts/queue_runs.py writes them into the queue of an experiment.

Workers take the smallest priority first. The numbers of splits come from configs/design.yaml, configs/unlearning.yaml and configs/published.yaml.
"""

from __future__ import annotations

from collections.abc import Iterator

from blindbydesign import config
from blindbydesign.analysis.reproduction import GRAPHS
from blindbydesign.core.world import BASE, GROUPS, NEW, PLANNED, RATED, SECOND_SPLITS, SPLITS
from blindbydesign.paths import RESULTS
from blindbydesign.unlearning.methods import METHODS, SETTINGS

PUBLISHED = config.load("published")
SELECTION = config.load("unlearning")["selection_splits"]
DOSES = ("D3", "D10", "D30")
CASES = (
    {("idea", d): n for d, n in PUBLISHED["idea"]["splits"].items()}
    | {("gnndelete", d): n for d, n in PUBLISHED["gnndelete"]["splits"].items()}
    | {("lethe", "Photo", d): n for d, n in PUBLISHED["lethe"]["splits"].items()}
)
LEAK_PARTS = {"bitcoinotc": 4, "bitcoinalpha": 2}
CURRENT_PARTS = {"bitcoinotc": (8, 2), "bitcoinalpha": (3, 1)}  # splits with and without unlearned models
CONTROL_PARTS = {"bitcoinotc": 2, "bitcoinalpha": 1}
SECOND = tuple(g + NEW for g in GRAPHS)


def round_two() -> Iterator[tuple[int, tuple]]:
    """The runs that docs/PLAN.md added on 2026-12-24. Those on the selected settings are in selected()."""
    for data, kind in (("Cora", "SGC"), ("CiteSeer", "SGC"), ("PubMed", "SGC"), ("Cora", "GCN")):
        for s in range(PUBLISHED["idea"]["splits"][data]):
            yield 25 if data == "PubMed" else 5, ("case", "idea_method", data, s, *([kind] if kind == "GCN" else []))
    for g in GRAPHS:
        for arm in ("N", *DOSES):
            for s in range(SPLITS[arm]):
                yield 8, ("search", g, arm, s)
        for s in range(SPLITS["L"]):
            for rounds in (100, 150):
                yield 8, ("search", g, "L", s, rounds)
        for s in range(PLANNED):
            for shift in (0, 1):
                yield 12, ("search_current", g, s, shift)
        for s in range(RATED):
            yield 60, ("central_average", g, s)
        for setting in SETTINGS:
            for s in SELECTION:
                for m in range(GROUPS):
                    yield 6, ("tuned", g, s, m, setting)
            for s in range(RATED if not setting.endswith("_plan") else 0):
                for m in range(GROUPS):
                    yield 15, ("tuned", g, s, m, setting)
                    yield 16, ("tuned", g, s, m, setting, 1)
                yield 20, ("rating_tuned", g, s, setting)
        for size in (1, 5):
            for s in range(RATED):
                for m in range(GROUPS):
                    for other in (0, 1):
                        yield 28, ("tuned", g, s, m, "gnndelete_plan", other, size)
    for g in SECOND:
        for s in SECOND_SPLITS:
            yield 8, ("search", g, "N", s)
    for g in GRAPHS + SECOND:  # point 22 of the plan
        for s in SECOND_SPLITS if g in SECOND else range(SPLITS["N"]):
            yield 9, ("search_direction", g, s)


def selected(g: str) -> Iterator[tuple[int, tuple]]:
    """Runs on the setting that analysis/select_settings.py picked for every method."""
    import json

    path = RESULTS / f"{g}_selected.json"
    if not path.exists():
        return
    setting = json.loads(path.read_text())["settings"]["gnndelete"]
    for s in range(RATED):
        yield 14, ("link", g, s, 1, 1)
        for part in range(LEAK_PARTS[g]):
            for wanted in (1, 0):
                yield 18, ("leak", g, s, part, LEAK_PARTS[g], wanted, 1)
        for size in (1, 5):
            for m in range(GROUPS):
                for other in (0, 1):
                    yield 17, ("tuned", g, s, m, setting, other, size)


def tasks() -> Iterator[tuple[int, tuple]]:
    yield from round_two()
    for g in GRAPHS:
        yield from selected(g)
    for net, data in PUBLISHED["trust_models"]["blindness"]:
        yield 1, ("case", "trust_models", "blindness", net, data)
    for args in (
        ("isolated",),
        ("idea", "Cora", "SGC"),
        ("idea", "CiteSeer", "SGC"),
        ("idea", "Cora", "GCN"),
        ("gnndelete", "DBLP"),
        ("lethe", "Photo", "easy"),
    ):
        yield 1, ("case", "blindness", *args)
    for (name, data, *kind), n in CASES.items():
        for s in range(n):
            yield 3, ("case", "evaluations", name, data, s, *kind)
            yield 4, ("case", "whole_request", name, data, s, *kind)
    for g in GRAPHS:
        for s in range(RATED):
            yield 6, ("case", "trust_models", "trustguard", g, s)
        for arm, n in SPLITS.items():
            for s in range(n):
                for m in range(GROUPS):
                    yield {"N": 20, "H": 60, "U": 70, "L": 80}.get(arm, 50), ("train", g, arm, s, m)
        for s in range(PLANNED):
            yield 20, ("train", g, "N", s, BASE)  # the original model
            yield 40, ("attack", g, "N", s)
            yield 45, ("link", g, s, int(s < RATED))
            yield 44, ("link_control", g, s)
            parts = CURRENT_PARTS[g][int(s >= RATED)]
            for part in range(parts):
                yield 90, ("current", g, s, part, parts, int(s < RATED))
            for part in range(CONTROL_PARTS[g]):
                yield 38, ("current_control", g, s, part, CONTROL_PARTS[g])
        for s in range(SPLITS["N"]):
            yield 30, ("rating", g, "N", s)
            for m in range(GROUPS):  # point 25 of the plan: models without two groups
                yield 26, ("train_two", g, s, m)
            yield 31, ("rating_two", g, s)
        for s in range(RATED):
            for m in range(GROUPS):
                for method in METHODS:
                    yield 35, ("unlearn", g, s, m, method)
                    yield 36, ("unlearn_other", g, s, m, method)
            yield 45, ("rating_unlearned", g, s)
            yield 45, ("rating_other", g, s)
            yield 45, ("rating_original", g, s + RATED)
            for part in range(LEAK_PARTS[g]):
                yield 46, ("leak", g, s, part, LEAK_PARTS[g])
            for arm in DOSES:
                yield 55, ("attack", g, arm, s)
                yield 55, ("rating", g, arm, s)
                yield 56, ("link_dose", g, arm, s)
        for s in range(5):
            yield 47, ("central", g, s)
            yield 10, ("central_rounds", g, s, 5, 9, 20)
        for s in SECOND_SPLITS:
            for m in range(GROUPS):
                yield 25, ("train", f"{g}-new", "N", s, m)
            yield 45, ("rating", f"{g}-new", "N", s)


def names() -> dict[str, int]:
    """Name of every run -> its priority."""
    return {"__".join(map(str, args)): priority for priority, args in tasks()}
