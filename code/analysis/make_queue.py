"""Write the task files of all runs into ../queue, or compare them with the runs of a pool.

    python analysis/make_queue.py            # fill the queue; then: python pool.py <workers> 45
    python analysis/make_queue.py --rest     # only the tasks that are not queued, running or done yet (the runs on the settings of
                                             # select_settings.py come only after that script)
    python analysis/make_queue.py --check    # do queue, running and done hold exactly these tasks?

A file name is <priority>__<task>__<arguments>; workers take the smallest name first.
"""
from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unlearn import SETTINGS  # noqa: E402
from world import OUT  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GRAPHS, METHODS = ("bitcoinotc", "bitcoinalpha"), ("finetune", "flip", "ascent", "push", "gnndelete", "influence")
SPLITS = {"N": 96, "H": 96, "U": 48, "L": 16, "D3": 24, "D10": 24, "D30": 24}
CASES = {("idea", "Cora"): 48, ("idea", "CiteSeer"): 48, ("idea", "PubMed"): 48, ("gnndelete", "DBLP"): 24, ("gnndelete", "PubMed"): 24, ("lethe", "Photo", "easy"): 24, ("lethe", "Photo", "hard"): 24}
LEAK_PARTS = {"bitcoinotc": 4, "bitcoinalpha": 2}
CURRENT_PARTS = {"bitcoinotc": (8, 2), "bitcoinalpha": (3, 1)}  # splits with and without unlearned models
CONTROL_PARTS = {"bitcoinotc": 2, "bitcoinalpha": 1}
SECOND = ("bitcoinotc-new", "bitcoinalpha-new")


def round_two() -> Iterator[tuple[int, tuple]]:
    """The additions of 2026-12-24 to PLAN.md. The runs of the selected settings are in selected()."""
    for data, n, kind in (("Cora", 48, "SGC"), ("CiteSeer", 48, "SGC"), ("PubMed", 48, "SGC"), ("Cora", 48, "GCN")):
        for s in range(n):
            yield 25 if data == "PubMed" else 5, ("case", "idea_method", data, s, *([kind] if kind == "GCN" else []))
    for g in GRAPHS:
        for arm, n in (("N", 96), ("D3", 24), ("D10", 24), ("D30", 24)):
            for s in range(n):
                yield 8, ("search", g, arm, s)
        for s in range(16):
            for rounds in (100, 150):
                yield 8, ("search", g, "L", s, rounds)
        for s in range(48):
            for shift in (0, 1):
                yield 12, ("search_current", g, s, shift)
        for s in range(24):
            yield 60, ("central_average", g, s)
        for setting in SETTINGS:
            for s in range(24, 30):
                for m in range(5):
                    yield 6, ("tuned", g, s, m, setting)
            for s in range(24 if not setting.endswith("_plan") else 0):
                for m in range(5):
                    yield 15, ("tuned", g, s, m, setting)
                    yield 16, ("tuned", g, s, m, setting, 1)
                yield 20, ("rating_tuned", g, s, setting)
        for size in (1, 5):
            for s in range(24):
                for m in range(5):
                    for other in (0, 1):
                        yield 28, ("tuned", g, s, m, "gnndelete_plan", other, size)
    for g in SECOND:
        for s in range(96, 120):
            yield 8, ("search", g, "N", s)
    for g in GRAPHS + SECOND:  # point 22 of the plan
        for s in range(96, 120) if g in SECOND else range(96):
            yield 9, ("search_direction", g, s)


def selected(g: str) -> Iterator[tuple[int, tuple]]:
    """Runs on the setting that select_settings.py picked for every method."""
    import json
    path = OUT / "results" / f"{g}_selected.json"
    if not path.exists():
        return
    setting = json.loads(path.read_text())["settings"]["gnndelete"]
    for s in range(24):
        yield 14, ("link", g, s, 1, 1)
        for part in range(LEAK_PARTS[g]):
            for wanted in (1, 0):
                yield 18, ("leak", g, s, part, LEAK_PARTS[g], wanted, 1)
        for size in (1, 5):
            for m in range(5):
                for other in (0, 1):
                    yield 17, ("tuned", g, s, m, setting, other, size)


def tasks() -> Iterator[tuple[int, tuple]]:
    yield from round_two()
    for g in GRAPHS:
        yield from selected(g)
    for net, data in (("trustguard", "bitcoinotc"), ("trustguard", "bitcoinalpha"), ("guardian", "advogato"), ("signedgcn", "bitcoinotc"), ("signedgcn", "bitcoinalpha")):
        yield 1, ("case", "trust_models", "blindness", net, data)
    for args in (("isolated",), ("idea", "Cora", "SGC"), ("idea", "CiteSeer", "SGC"), ("idea", "Cora", "GCN"), ("gnndelete", "DBLP"), ("lethe", "Photo", "easy")):
        yield 1, ("case", "blind_check", *args)
    for (name, data, *kind), n in CASES.items():
        for s in range(n):
            yield 3, ("case", "evaluations", name, data, s, *kind)
            yield 4, ("case", "whole_request", name, data, s, *kind)
    for g in GRAPHS:
        for s in range(24):
            yield 6, ("case", "trust_models", "trustguard", g, s)
        for arm, n in SPLITS.items():
            for s in range(n):
                for m in range(5):
                    yield {"N": 20, "H": 60, "U": 70, "L": 80}.get(arm, 50), ("train", g, arm, s, m)
        for s in range(48):
            yield 20, ("train", g, "N", s, 9)  # the original model
            yield 40, ("attack", g, "N", s)
            yield 45, ("link", g, s, int(s < 24))
            yield 44, ("link_control", g, s)
            parts = CURRENT_PARTS[g][int(s >= 24)]
            for part in range(parts):
                yield 90, ("current", g, s, part, parts, int(s < 24))
            for part in range(CONTROL_PARTS[g]):
                yield 38, ("current_control", g, s, part, CONTROL_PARTS[g])
        for s in range(96):
            yield 30, ("rating", g, "N", s)
            for m in range(5):  # point 25 of the plan: models without two groups
                yield 26, ("train_two", g, s, m)
            yield 31, ("rating_two", g, s)
        for s in range(24):
            for m in range(5):
                for method in METHODS:
                    yield 35, ("unlearn", g, s, m, method)
                    yield 36, ("unlearn_other", g, s, m, method)
            yield 45, ("rating_unlearned", g, s)
            yield 45, ("rating_other", g, s)
            yield 45, ("rating_original", g, s + 24)
            for part in range(LEAK_PARTS[g]):
                yield 46, ("leak", g, s, part, LEAK_PARTS[g])
            for arm in ("D3", "D10", "D30"):
                yield 55, ("attack", g, arm, s)
                yield 55, ("rating", g, arm, s)
                yield 56, ("link_dose", g, arm, s)
        for s in range(5):
            yield 47, ("central", g, s)
            yield 10, ("central_rounds", g, s, 5, 9, 20)
        for s in range(96, 120):
            for m in range(5):
                yield 25, ("train", f"{g}-new", "N", s, m)
            yield 45, ("rating", f"{g}-new", "N", s)


def main() -> None:
    names = {"__".join(map(str, args)): priority for priority, args in tasks()}
    found = [n.split("__", 1)[1] for d in ("queue", "running", "done") if (ROOT / d).exists() for n in os.listdir(ROOT / d) if n != "STOP"]
    if "--rest" in sys.argv:
        names = {n: p for n, p in names.items() if n not in set(found)}
    if "--check" in sys.argv:
        print(f"{len(names)} tasks in the plan, {len(found)} found; missing {sorted(set(names) - set(found))[:8]}; not in the plan {sorted(set(found) - set(names))[:8]}")
        raise SystemExit(set(names) != set(found) or len(found) != len(set(found)))
    (ROOT / "queue").mkdir(exist_ok=True)
    for name, priority in names.items():
        (ROOT / "queue" / f"{priority:03d}__{name}").touch()
    print(f"{len(names)} tasks queued")


if __name__ == "__main__":
    main()
