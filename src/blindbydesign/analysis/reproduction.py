"""Compute the numbers of the paper again from the archived scores, all of them or those of one table, figure or section.

The analysis consists of steps. Every step is a process of its own and writes one file with results. results/reference/sources.json says which
of these files each number comes from, so a single table needs only a few steps.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from blindbydesign.analysis import places
from blindbydesign.paths import REFERENCE, SRC

GRAPHS = ("bitcoinotc", "bitcoinalpha")  # of the paper; configs/graphs.yaml may have more
PLANNED = (
    "trace",
    "dose",
    "attacks",
    "ratings",
    "unlearn",
    "insiders",
    "leaks",
    "requests",
    "link",
    "current",
    "current_control",
    "newusers",
    "utility",
    "central",
)
LATER = (
    "per_user",
    "common",
    "stops",
    "low_rate",
    "reverse",
    "exposed",
    "search",
    "settings",
    "chosen",
    "small",
    "average",
    "compare",
    "exact",
    "exact_left",
    "longer",
)
# result file -> the module that writes it, with its arguments
STEPS = {
    **{f"{g}_{s}": ["planned", g, s] for g in GRAPHS for s in PLANNED},
    **{f"{g}_more_{s}": ["additions", g, s] for g in GRAPHS for s in LATER},
    **{f"{g}_describe": ["descriptives", g] for g in GRAPHS},
    "cases": ["published_report"],
    "training_time": ["training_time"],
    "exact_rule": ["exact_rule"],
}
AFTER = {"exact_rule": [f"{g}_more_exact_left" for g in GRAPHS]}  # steps that read the results of other steps


def run(module: str, arguments: Iterable[str], results: Path) -> tuple[bool, float, str]:
    """One step in a process of its own, on one CPU core: success, seconds, last lines of its output."""
    start = time.time()
    env = os.environ | {
        "BBD_RESULTS": str(results),
        "OMP_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": os.pathsep.join([str(SRC), os.environ.get("PYTHONPATH", "")]),
    }
    done = subprocess.run(
        [sys.executable, "-W", "ignore", "-m", f"blindbydesign.analysis.{module}", *arguments],
        capture_output=True,
        text=True,
        env=env,
    )
    return done.returncode == 0, time.time() - start, (done.stdout + done.stderr)[-1500:]


def sources() -> dict[str, list[str]]:
    """Number -> the result files that it comes from."""
    return json.loads((REFERENCE / "sources.json").read_text())


def names_of(place: str) -> list[str]:
    """The numbers of a table, figure or section."""
    p = places.layout()["places"][place]
    return [*p["names"], *([p["rows"]] if "rows" in p else [])]


def steps_for(names: Iterable[str]) -> list[str]:
    """The steps that compute the given numbers, in the order of STEPS."""
    known, needed = sources(), set()
    for name in names:
        needed.update(known[name])
    for step in list(needed):
        needed.update(AFTER.get(step, []))
    return [s for s in STEPS if s in needed]


def compute(steps: Iterable[str], output: Path, workers: int, say: Callable[[str], None], resume: bool = False) -> int:
    """Run the steps, then write numbers.json into `output`, and two_tests.md if all steps were asked for. With `resume`, a step with a result is not run again. Returns the number of failures."""
    results, steps, failed = output / "analysis", list(steps), 0
    results.mkdir(parents=True, exist_ok=True)
    waiting = [s for s in steps if not (resume and (results / f"{s}.json").exists())]
    if len(waiting) < len(steps):
        say(f"{len(steps) - len(waiting)} of {len(steps)} steps have results already")
    with ThreadPoolExecutor(workers) as pool:
        for batch in ([s for s in waiting if s not in AFTER], [s for s in waiting if s in AFTER]):
            for name, (good, seconds, text) in zip(
                batch, pool.map(lambda s: run(STEPS[s][0], STEPS[s][1:], results), batch)
            ):
                failed += not good
                say(f"{'done  ' if good else 'FAILED'} {seconds:4.0f} s  {name}" + ("" if good else f"\n{text}"))
    for module in ("paper_numbers", "two_tests") if set(steps) == set(STEPS) else ("paper_numbers",):
        good, seconds, text = run(module, [], results)
        failed += not good
        if not good:
            say(f"FAILED {seconds:4.0f} s  {module}\n{text}")
    return failed


def differing(names: Iterable[str], output: Path) -> list[str]:
    """Those of the given numbers that differ from the paper."""
    new, paper = places.numbers(output), places.numbers()
    return sorted(n for n in names if new.get(n) != paper.get(n))


def not_computed(names: Iterable[str], output: Path) -> set[str]:
    """Those of the given numbers that come from a step without a result in `output`."""
    known, ready = sources(), {f.stem for f in (output / "analysis").glob("*.json")}
    return {n for n in names if not set(known.get(n, [])) <= ready}


def write_tables(output: Path, source: Path, only: Iterable[str] | None = None) -> list[Path]:
    """Every table of the paper as Markdown and as CSV, from the numbers in `source`."""
    values, layout, made = places.numbers(source), places.layout(), []
    output.mkdir(parents=True, exist_ok=True)
    for name, place in layout["places"].items():
        if "rows" in place and (only is None or name in only):
            stem = output / name.lower().replace(" ", "_")
            stem.with_suffix(".md").write_text(places.as_markdown(name, place, values, layout["refs"]))
            stem.with_suffix(".csv").write_text(places.as_csv(place, values, layout["refs"]))
            made += [stem.with_suffix(".md"), stem.with_suffix(".csv")]
    return made
