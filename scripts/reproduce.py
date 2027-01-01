"""Compute the numbers, tables and plots of the paper again from the archived scores, and compare them with the paper.

    python scripts/reproduce.py                          # everything in the paper: all numbers, all tables, Figures 2 to 4 (1 to 2 minutes)
    python scripts/reproduce.py "Table 4" "Figure 2"     # only these tables, figures or sections
    python scripts/reproduce.py --group ablations        # a group of tables and figures: main or ablations
    python scripts/reproduce.py --list                   # what can be reproduced, and the steps behind it
    python scripts/reproduce.py --compare                # compute nothing; compare the results that are there with the paper

Results go to results/reproduced: the results of every step (analysis/), all numbers (numbers.json), the tables as Markdown and CSV (tables/), the
plots with their values as CSV (figures/), a report (report.md) and a log (log.txt). The command trains nothing and needs no GPU. It ends with exit code 0 only if every number and
every plotted value agrees.
"""

import argparse
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from blindbydesign.analysis import figures, places, reproduction  # noqa: E402
from blindbydesign.paths import ARCHIVE, REFERENCE, REPRODUCED, shown  # noqa: E402

GROUPS = {
    "main": ["Table 2", "Table 3", "Table 4", "Figure 1", "Figure 2", "Figure 3", "Section 6.4"],  # the central claims
    "ablations": ["Table 6", "Table 7", "Table 8", "Table 9", "Figure 2", "Figure 4"],
}  # controls, robustness, settings


def steps_of(place: str) -> list[str]:
    """The steps behind a place, including those that a plot reads."""
    names = reproduction.names_of(place) if place in places.layout()["places"] else []
    plot = figures.FIGURES[place][2] if place in figures.FIGURES else ()
    needed = {*reproduction.steps_for(names), *(f"{g}_{s}" for g in reproduction.GRAPHS for s in plot)}
    return [s for s in reproduction.STEPS if s in needed]


def compare(wanted: list[str], everything: bool, options: argparse.Namespace, say) -> tuple[list, set[str], set[str]]:
    """Compare the results in the output folder with the paper. Returns one row per place, what differs, and what is not computed yet."""
    rows, differ, later = [], set(), set()
    for p in wanted:
        names, plotted, wrong = reproduction.names_of(p) if p in places.layout()["places"] else [], 0, []
        if options.compare:  # a part of the results may not be there yet; that is no difference
            later |= (gone := reproduction.not_computed(names, options.output))
            names = [n for n in names if n not in gone]
        if p in figures.FIGURES:
            if not figures.missing(options.output, p):
                plotted, wrong = figures.compare(options.output, p)
            elif options.compare:
                later.add(f"{p}, plotted values")
            else:
                wrong = [f"{p}, plotted values"]
        wrong = [*reproduction.differing(names, options.output), *wrong]
        differ.update(wrong)
        rows.append((p, len(names) + plotted, len(wrong), ", ".join(wrong[:5])))
    total = sum(n for _, n, _, _ in rows)
    if everything:
        every = places.numbers().keys() | places.numbers(options.output).keys()
        later |= reproduction.not_computed(every, options.output) if options.compare else set()
        differ.update(reproduction.differing(every - later, options.output))
        tests = options.output / "two_tests.md"
        if not later and not (tests.exists() and tests.read_text() == (REFERENCE / "two_tests.md").read_text()):
            differ.add("two_tests.md")
        plotted = sum(n for p, n, _, _ in rows if p in figures.FIGURES)
        found = f"{len(every - later)} numbers and {plotted} plotted values compared"
    else:
        found = f"{len(rows)} places with {total} numbers, tables and plotted values compared"
    say(f"{found}, {len(differ)} differ {sorted(differ)[:8] or ''}".rstrip())
    if later:
        say(
            f"{len(later)} numbers are not computed yet and were left out. python scripts/reproduce.py --resume computes them"
        )
    return rows, differ, later


def main() -> int:
    known = [*places.layout()["places"], *(p for p in figures.FIGURES if p not in places.layout()["places"])]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "places",
        nargs="*",
        metavar="PLACE",
        help='for example "Table 4", "Figure 2" or "Section 6.2"; without one, everything',
    )
    parser.add_argument(
        "--group", choices=GROUPS, help="main: the central claims; ablations: controls, robustness and settings"
    )
    parser.add_argument(
        "--output", type=Path, default=REPRODUCED, help="folder of the results (default: results/reproduced)"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="steps at the same time, one CPU core and up to 3 GB of memory each (default: %(default)s)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="keep the results of steps that are finished, for example after an interruption",
    )
    parser.add_argument("--no-figures", action="store_true", help="do not draw the plots")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="compute nothing, only compare the results in the output folder with the paper",
    )
    parser.add_argument(
        "--list", action="store_true", help="list the places and the number of steps behind each of them"
    )
    options = parser.parse_args()
    if options.list:
        for p in known:
            print(f"{p:12s} {len(steps_of(p)):2d} of {len(reproduction.STEPS)} steps")
        return 0
    lookup = {p.lower(): p for p in known}
    wanted = [lookup.get(p.lower()) for p in options.places]
    if None in wanted:
        raise SystemExit(f"There is no {options.places[wanted.index(None)]!r}. Known places: {', '.join(known)}")
    wanted += GROUPS.get(options.group, [])
    wanted, everything = wanted or known, not wanted
    if not ARCHIVE.exists():
        raise SystemExit(f"{shown(ARCHIVE)} is missing. The download of the repository is not complete.")
    options.output.mkdir(parents=True, exist_ok=True)
    start, failed = time.time(), 0
    with open(options.output / "log.txt", "a") as log:

        def say(line: str) -> None:
            print(line, flush=True)
            print(line, file=log, flush=True)

        say(
            f"# {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC, Python {platform.python_version()}, {'everything' if everything else ', '.join(wanted)}"
        )
        if not options.compare:
            steps = (
                list(reproduction.STEPS)
                if everything
                else [s for s in reproduction.STEPS if any(s in steps_of(p) for p in wanted)]
            )
            say(f"{len(steps)} steps, {options.workers} at the same time")
            failed = reproduction.compute(steps, options.output, options.workers, say, options.resume)
        elif not (options.output / "numbers.json").exists():
            raise SystemExit(
                f"{shown(options.output.resolve())} has no results yet. Run this command without --compare first."
            )
        rows, differ, later = compare(wanted, everything, options, say)
        if later and not any(n for _, n, _, _ in rows):
            raise SystemExit("There is nothing to compare yet. Run this command without --compare first.")
        ready = [
            p for p in wanted if p in places.layout()["places"] and not later.intersection(reproduction.names_of(p))
        ]
        if tables := reproduction.write_tables(options.output / "tables", options.output, ready):
            say(f"tables: {len(tables) // 2} in {shown((options.output / 'tables').resolve())}")
        plots = [p for p in wanted if p in figures.FIGURES]
        if plots and not (options.no_figures or options.compare or failed):
            figures.draw(options.output, options.output / "figures", plots)
            say(f"plots: {', '.join(plots)} in {shown((options.output / 'figures').resolve())}")
        bad = failed + len(differ)
        agree = f"{'what is there' if later else 'everything'} agrees with the paper"

        report = [
            "# Results computed on this machine",
            "",
            f"{time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC, Python {platform.python_version()} on {platform.system()} ({platform.machine()}), {time.time() - start:.0f} s. "
            "All numbers were computed from the archived scores in results/scores and compared with the paper (results/reference).",
            "",
            "| Place in the paper | Numbers, tables and plotted values | Different | Which |",
            "| --- | --- | --- | --- |",
            *(f"| {p} | {n} | {w} | {which} |" for p, n, w, which in rows),
            "",
            f"Result: {agree if not bad else f'{bad} problems, see log.txt'}.",
        ]
        (options.output / "report.md").write_text("\n".join(report) + "\n")
        say(
            f"{agree if not bad else f'{bad} problems'} ({time.time() - start:.0f} s); report: {shown((options.output / 'report.md').resolve())}"
        )
    return int(bad > 0)


if __name__ == "__main__":
    raise SystemExit(main())
