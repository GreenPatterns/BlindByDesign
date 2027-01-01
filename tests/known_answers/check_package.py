"""The parts that are not statistics: configuration, queue, tables, files, error messages. Takes a few seconds.

python tests/known_answers/check_package.py
"""

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np

from blindbydesign import config, crossed, others_minus_own
from blindbydesign.analysis import figures, places, reproduction
from blindbydesign.core.world import DATASETS, GROUPS, World
from blindbydesign.paths import REPRODUCED
from blindbydesign.runs import schedule, tasks
from blindbydesign.unlearning.methods import METHODS, SETTINGS

bad = 0


def expect(what: str, good: bool) -> None:
    global bad
    bad += not good
    print("ok  " if good else "FAIL", what)


# the numbers of splits, runs and settings that the paper states
design, paper = config.load("design"), places.numbers()
expect(
    "96 splits and 480 models in the main analysis",
    [paper["nSplits"], paper["nModelsMain"]]
    == [str(design["kinds"]["N"]["splits"]), str(GROUPS * design["kinds"]["N"]["splits"])],
)
expect(
    "24 settings of five methods, and the one setting of the control",
    len(SETTINGS) == 24 and {m for m, _ in SETTINGS.values()} == set(METHODS) - {"push"},
)
names = schedule.names()
expect(
    "23,487 runs before the settings are selected, all with a known task",
    len(names) == 23487 and {n.split("__")[0] for n in names} <= set(tasks.TASKS),
)
# every split assigns every audited node to one group, and groups differ by at most one node
for graph in DATASETS[:2]:
    w = World(graph)
    sizes = [np.bincount(w.groups(s), minlength=GROUPS) for s in range(96)]
    expect(
        f"{graph}: {len(w.users)} audited nodes in {GROUPS} groups of equal size up to one",
        all(s.sum() == len(w.users) and np.ptp(s) <= 1 for s in sizes),
    )
    first, second = set(w.users), set(World(f"{graph}-new").users)
    expect(
        f"{graph}: the two sets of audited nodes have the same size and share no node",
        len(first) == len(second) and not first & second,
    )
# the two rows of Algorithm 1: the tables of trace and success have constant row sums
fit = np.random.default_rng(0).normal(size=(6, 20, 5))
expect("the rows of the trace table sum to 0", np.allclose(others_minus_own(fit).sum(-1), 0))
own = np.tile(np.arange(20) % 5, (6, 1))
expect(
    "the p-value of the smallest effect is 1, and none is 0",
    crossed(np.zeros((6, 20, 5)), own)["p"] == 1.0 and crossed(others_minus_own(fit), own, draws=99)["p"] >= 0.01,
)
# tables and places
layout = places.layout()
known = {n for p in layout["places"].values() for n in p["names"]} | {
    p["rows"] for p in layout["places"].values() if "rows" in p
}
expect(
    f"all {len(known)} numbers and tables of the text exist and have a value",
    known <= set(paper) and not any("??" in paper[n] for n in known),
)
expect("every number has a list of results that it comes from", set(reproduction.sources()) == set(paper))
for name, place in layout["places"].items():
    if "rows" in place:
        text, table = (
            places.as_text(place, paper, layout["refs"]),
            places.as_markdown(name, place, paper, layout["refs"]),
        )
        if (
            "\\" in text
            or "{" in text
            or len({line.count("|") - line.count("\\|") for line in table.splitlines() if line.startswith("|")}) != 1
        ):
            expect(f"{name} as text and Markdown", False)
expect(
    "LaTeX as plain text",
    places.plain(r"\tintup{$\phantom{1}54.7\pm8.6$}") == "54.7±8.6 ^"
    and places.plain(r"$\mathbf{0}\mathbf{.445}$", star=True) == "0.445*",
)
# the values of the plots: the comparison notices one changed value, and a missing one
rows = {n: figures.values(REPRODUCED, n) for n in figures.FIGURES if not figures.missing(REPRODUCED, n)}
for name, values in rows.items():
    original = figures.values
    expect(f"{name}: no plotted value differs from the paper", figures.compare(REPRODUCED, name)[1] == [])
    for changed in ([(*values[0][:3], "9.99", *values[0][4:]), *values[1:]], values[1:]):
        figures.values = lambda *_: changed
        expect(f"{name}: one changed or missing value is found", len(figures.compare(REPRODUCED, name)[1]) == 1)
    figures.values = original
# messages instead of tracebacks
with tempfile.TemporaryDirectory() as folder:
    for command, wanted in (
        (["scripts/show.py", "Table 99"], "There is no place"),
        (["scripts/reproduce.py", "Table 99"], "Known places"),
        (["scripts/queue_runs.py", "--output", folder, "trian__bitcoinotc__N__0__0"], "There is no task"),
        (["scripts/queue_runs.py", "--output", folder, "train__bitcoinalfa__N__0__0"], "there is no graph"),
        (["scripts/queue_runs.py", "--output", folder, "--selected"], "needs the finished runs"),
        (["scripts/add_graph.py", "mygraph", "no_such_file.csv"], "is missing"),
        (["scripts/add_graph.py", "bitcoinotc", "--remove"], "is not a graph that was added"),
        (["scripts/analyze.py", "nograph", "trace"], "There is no graph"),
        (["scripts/reproduce.py", "--compare", "--output", folder], "has no results yet"),
        (["scripts/run_queue.py", "--output", folder], "has no runs waiting"),
        (["scripts/analyze.py", "bitcoinotc", "tarce"], "There is no section"),
        (["scripts/make_figures.py", "--from", folder], "scripts/reproduce.py"),
        (["scripts/rate_method.py", "nothing", "--output", folder], "There is no method"),
        (["-m", "blindbydesign.runs.runner", "1"], "needs a folder of its own"),
    ):
        done = subprocess.run(
            [sys.executable, "-W", "ignore", *command],
            cwd=ROOT,
            capture_output=True,
            text=True,
            env={"PATH": "", "PYTHONPATH": "src", "HOME": folder},
        )
        text = done.stdout + done.stderr
        expect(
            f"{' '.join(command[:1])}: {wanted!r}", done.returncode != 0 and wanted in text and "Traceback" not in text
        )
print(f"{bad} problems")
raise SystemExit(bad > 0)
