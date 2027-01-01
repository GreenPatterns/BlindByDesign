"""Run single sections of the analysis, on the archived scores or on your own runs.

    python scripts/analyze.py bitcoinotc trace                                 # on the archived scores
    python scripts/analyze.py bitcoinalpha trace --scores runs/mine            # on the runs of an experiment of your own
    python scripts/analyze.py --list

The command prints the first estimates and writes all of them to results/reproduced/analysis, or to runs/mine/results. Values are in nats; the paper prints thousandths (mnat). A section uses
all splits whose runs are complete, and its result says how many.
"""

import argparse
import json
import os
import sys
import warnings
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


SHOWN = 12  # estimates on the screen per section


def estimates(result: dict, name: str = "") -> Iterator[str]:
    """One line for every estimate with an interval, however deep it lies in the result."""
    if isinstance(result, dict):
        if isinstance(result.get("estimate"), float) and "ci" in result:
            p = f", p = {result['p']:.4f}" if isinstance(result.get("p"), float) else ""
            yield f"  {name[3:]:40s} {result['estimate']:9.5f} [{result['ci'][0]:.5f}, {result['ci'][1]:.5f}]{p}"
        for key, value in result.items():
            yield from estimates(value, f"{name} > {key}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "graph", nargs="?", help="bitcoinotc, bitcoinalpha, or a graph that you added with scripts/add_graph.py"
    )
    parser.add_argument("sections", nargs="*")
    parser.add_argument(
        "--scores", type=Path, help="folder of your own experiment (the --output of scripts/run_queue.py)"
    )
    parser.add_argument("--list", action="store_true", help="list the sections")
    options = parser.parse_args()
    if options.scores:
        os.environ["BBD_OUT"] = str(options.scores.resolve())  # paths.py reads it when it is imported
    from blindbydesign.analysis import additions, planned
    from blindbydesign.core.world import DATASETS
    from blindbydesign.paths import RESULTS, shown

    if options.list or not options.graph:
        for title, module in (("planned", planned), ("added later", additions)):
            print(f"\nSections, {title}:")
            for name, f in module.SECTIONS.items():
                print(f"  {name:16s} {(f.__doc__ or '').strip().splitlines()[0] if f.__doc__ else ''}")
        return 0
    if options.graph not in DATASETS:
        raise SystemExit(f"There is no graph {options.graph!r}. Graphs: {', '.join(DATASETS)}")
    # edges of a client's first snapshot have no score (NaN); they never enter a result
    warnings.filterwarnings("ignore", "invalid value encountered in logaddexp")
    for section in options.sections or [*planned.SECTIONS, *additions.SECTIONS]:
        module, prefix = (planned, "") if section in planned.SECTIONS else (additions, "more_")
        if section not in module.SECTIONS:
            raise SystemExit(f"There is no section {section!r}. `python scripts/analyze.py --list` lists them.")
        module.run(options.graph, [section])
        path = RESULTS / f"{options.graph}_{prefix}{section}.json"
        lines = list(estimates(json.loads(path.read_text())))
        print(f"{section}: {shown(path)}", *lines[:SHOWN], sep="\n")
        if len(lines) > SHOWN:
            print(f"  ... and {len(lines) - SHOWN} more estimates in the file")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
