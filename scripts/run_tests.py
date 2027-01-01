"""Run the known-answer tests (Appendix F of the paper): made-up data whose answer is known, and second implementations of the same step.

    python scripts/run_tests.py                       # all tests without downloads, in parallel (about 8 minutes with 12 workers)
    python scripts/run_tests.py --quick               # the tests that take less than a minute each
    python scripts/run_tests.py --only theorem        # the tests with this word in their name
    python scripts/run_tests.py --third-party         # also the tests against the code of other authors (after scripts/fetch_third_party.py)
    python scripts/run_tests.py --list

Every line must begin with "passed". The first lines of each file in tests/known_answers say what the test compares.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRAPHS = ("bitcoinotc", "bitcoinalpha")
SLOW = [
    ["check_level.py", "7", "100000", "null"],
    ["check_absent.py", "bitcoinalpha", "0", "influence"],
    ["check_repeat.py", "training"],
    *(["check_round.py", g, "double", "0,1,2,3"] for g in GRAPHS),
    *(["check_absent.py", "bitcoinalpha", "0", m] for m in ("flip", "push", "finetune", "gnndelete")),
    *(["check_readout.py", g, kind, n, "3"] for g in GRAPHS for kind, n in (("isolated", "3"), ("known", "5"))),
]
QUICK = [
    ["check_package.py"],
    ["check_blind.py"],
    ["check_theorem.py", "real"],
    ["check_level.py", "7", "500"],
    ["check_published_report.py"],
    ["check_left.py"],
    ["check_shift.py"],
    ["check_additions.py"],
    ["check_idea_update.py"],
    ["check_absent.py", "bitcoinalpha", "3", "ascent"],
    *(
        [name, g, *rest]
        for g in GRAPHS
        for name, *rest in (
            ("check_readout.py", "edges"),
            ("check_observer.py", "0", "20"),
            ("check_link_attack.py", "1"),
            ("check_planned.py",),
            ("check_sections.py",),
            ("check_stored_models.py",),
            ("check_current_graph.py", "0", "0,5,9"),
            ("check_states.py",),
        )
    ),
]
THIRD_PARTY = [["check_evaluations.py"], ["check_repeat.py", "gnndelete", "idea", "lethe", "trustguard"]]
ARCHIVED = (
    "check_stored_models.py",
    "check_current_graph.py",
    "check_absent.py",
    "check_states.py",
    "check_package.py",
)  # these read the archived scores, the others get an empty folder


def run(test: list[str]) -> tuple[list[str], bool, float, str]:
    start = time.time()
    env = os.environ | {"OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}
    with tempfile.TemporaryDirectory() as folder:
        env = {k: v for k, v in env.items() if k not in ("BBD_OUT", "BBD_RESULTS")} | (
            {} if test[0] in ARCHIVED else {"BBD_OUT": folder}
        )
        done = subprocess.run(
            [sys.executable, "-W", "ignore", str(ROOT / "tests/known_answers" / test[0]), *test[1:]],
            capture_output=True,
            text=True,
            env=env,
            cwd=ROOT,
        )
    return test, done.returncode == 0, time.time() - start, (done.stdout + done.stderr)[-1500:]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="leave out the slow tests")
    parser.add_argument("--only", metavar="WORD", help="only tests with this word in their name or arguments")
    parser.add_argument("--third-party", action="store_true", help="also compare with the code of other authors")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(12, len(os.sched_getaffinity(0))),
        help="tests at the same time (default: %(default)s)",
    )
    parser.add_argument("--list", action="store_true")
    options = parser.parse_args()
    tests = ([] if options.quick else SLOW) + QUICK + (THIRD_PARTY if options.third_party else [])
    tests = [t for t in tests if not options.only or options.only in " ".join(t)]
    if options.list:
        print("\n".join(" ".join(t) for t in tests))
        return 0
    if not tests:
        raise SystemExit(f"no test has {options.only!r} in its name")
    start, bad = time.time(), 0
    with ThreadPoolExecutor(options.workers) as pool:
        for test, good, seconds, text in pool.map(run, tests):
            bad += not good
            print(
                f"{'passed' if good else 'FAILED'}  {seconds:4.0f} s  {' '.join(test)}" + ("" if good else f"\n{text}"),
                flush=True,
            )
    print(f"{len(tests)} tests, {bad} failed ({time.time() - start:.0f} s)")
    return int(bad > 0)


if __name__ == "__main__":
    raise SystemExit(main())
