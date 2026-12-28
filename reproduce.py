"""Compute every number of the paper from the stored scores and compare it with the numbers that the paper prints.

    python reproduce.py                # work in a temporary folder and report differences
    python reproduce.py --keep mine    # also keep the computed results in the folder mine/, for show.py and for the plots
    python reproduce.py --tests        # run the known-answer tests as well

Needs no GPU and no training.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GRAPHS, WORKERS = ("bitcoinotc", "bitcoinalpha"), min(8, os.cpu_count() or 1)
SECTIONS = ("trace", "dose", "attacks", "ratings", "unlearn", "insiders", "leaks", "requests", "link", "current", "current_control", "newusers", "utility", "central")
MORE = ("per_user", "common", "stops", "low_rate", "reverse", "exposed", "search", "settings", "chosen", "small", "average", "compare", "exact", "exact_left", "longer")
# known-answer tests; check_evaluations.py and the rest of check_repeat.py need the download of fetch.py and are left out
TESTS = [["check_blind.py"], ["check_theorem.py", "real"], ["check_level.py", "7", "500"], ["check_cases_report.py"], ["check_repeat.py", "training"], ["check_left.py"], ["check_shift.py"], ["check_more.py"], ["check_idea_update.py"],
         *(["check_absent.py", "bitcoinalpha", "3" if m == "ascent" else "0", m] for m in ("finetune", "flip", "ascent", "push", "gnndelete", "influence"))]
for _g in GRAPHS:
    TESTS += [["check_round.py", _g, "double", "1"], ["check_readout.py", _g, "edges"], ["check_readout.py", _g, "isolated", "3", "3"], ["check_readout.py", _g, "known", "5", "3"],
              ["check_rating.py", _g, "0", "20"], ["check_link.py", _g, "1"], ["check_analyze.py", _g], ["check_sections.py", _g], ["check_stored_models.py", _g], ["check_current.py", _g, "0", "0,5,9"], ["check_states.py", _g]]
STORED = ("check_stored_models.py", "check_current.py", "check_absent.py", "check_states.py")  # these read stored models and scores, the others need an empty folder


def run(command: list[str], out: Path) -> tuple[str, int, str, float]:
    start = time.time()
    env = os.environ | {"PANEL_OUT": str(out), "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": os.pathsep.join([str(ROOT / "base/analysis/shim"), os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, *command], cwd=ROOT / "code", capture_output=True, text=True, env=env)
    return " ".join(command), done.returncode, (done.stdout + done.stderr)[-1500:], time.time() - start


def numbers(path: Path) -> dict[str, str]:
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*?)\}\s*(?=\\newcommand|\Z)", path.read_text(), re.S))


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute every number of the paper from the stored scores and compare it with the paper.")
    parser.add_argument("--tests", action="store_true", help="run the known-answer tests as well")
    parser.add_argument("--keep", type=Path, metavar="FOLDER", help="keep the computed results in this folder")
    options, bad = parser.parse_args(), 0
    with tempfile.TemporaryDirectory() as tmp:
        out, paper = Path(tmp) / "out", Path(tmp) / "paper"
        out.mkdir()
        for d in (ROOT / "out").iterdir():
            (out / d.name).symlink_to(d)
        shutil.copytree(ROOT / "literature", paper)  # what other papers print: the survey and scores for comparison
        (paper / "results").mkdir()
        steps = [[["analysis/analyze.py", g, s] for g in GRAPHS for s in SECTIONS] + [["analysis/more.py", g, s] for g in GRAPHS for s in MORE]
                 + [["analysis/describe.py"], ["analysis/cases_report.py"], ["analysis/training_time.py"]], [["analysis/exact_rule.py"]], [["analysis/write_macros.py", str(paper)]], [["analysis/two_tests.py", str(paper)]]]
        with ThreadPoolExecutor(WORKERS) as pool:
            for commands in steps:
                for name, code, text, seconds in pool.map(lambda c: run(c, out), commands):
                    bad += code != 0
                    print(f"{'done' if code == 0 else 'FAILED'}  {seconds:5.0f} s  {name}" + (f"\n{text}" if code else ""), flush=True)
            made, other = paper / "results/macros_panel.tex", paper / "results/two_tests.md"
            new, printed = numbers(made) if made.exists() else {}, json.loads((ROOT / "expected/numbers.json").read_text())
            differing = sorted(k for k in new.keys() | printed.keys() if new.get(k) != printed.get(k))
            bad += bool(differing)
            print(f"numbers: {len(printed)} compared, {len(differing)} differ {differing[:8] or ''}", flush=True)
            agree = other.exists() and other.read_text() == (ROOT / "expected/two_tests.md").read_text()
            bad += not agree
            print(f"two_tests.md: {'the same' if agree else 'DIFFERS'}", flush=True)
            if options.keep:
                shutil.copytree(out / "results", options.keep / "results", dirs_exist_ok=True)
                (options.keep / "numbers.json").write_text(json.dumps(new, indent=1))
                if other.exists():
                    shutil.copyfile(other, options.keep / "two_tests.md")
                print(f"kept: {options.keep}", flush=True)
            if options.tests:
                folders = [out if t[0] in STORED else Path(tmp) / f"test{i}" for i, t in enumerate(TESTS)]
                for f in folders:
                    f.mkdir(exist_ok=True)
                for name, code, text, seconds in pool.map(lambda c: run([f"tests/{c[0][0]}", *c[0][1:]], c[1]), zip(TESTS, folders)):
                    bad += code != 0
                    print(f"{'passed' if code == 0 else 'FAILED'}  {seconds:5.0f} s  {name}" + (f"\n{text}" if code else ""), flush=True)
    print("everything agrees" if not bad else f"{bad} problems")
    return bad


if __name__ == "__main__":
    raise SystemExit(main() > 0)
