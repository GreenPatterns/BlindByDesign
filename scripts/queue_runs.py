"""Put training runs and attacks into the queue of an experiment. scripts/run_queue.py then works them off.

    python scripts/queue_runs.py --output runs/full                      # the runs of the paper (23,487 of 24,783)
    python scripts/queue_runs.py --output runs/full --selected           # later: pick the setting of every method, then add the remaining 1,296 runs
    python scripts/queue_runs.py --output runs/mine train__bitcoinalpha__N__0__3 rating__bitcoinotc__N__5     # single runs by name
    python scripts/queue_runs.py --output runs/mine --matching train__bitcoinalpha__N__                       # all runs of the paper whose name begins so
    python scripts/queue_runs.py --output runs/full --check              # does the experiment hold exactly the runs of the paper?

A name is <task>__<argument>__<argument>__... . docs/EXPERIMENTS.md lists the tasks. Runs that are queued, running or done are not added again.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="single runs; without a name, all runs of the paper")
    parser.add_argument("--output", type=Path, required=True, help="folder of the experiment, for example runs/full")
    parser.add_argument("--matching", metavar="START", help="the runs of the paper whose name begins with this text")
    parser.add_argument(
        "--selected",
        action="store_true",
        help="pick the setting with the highest utility for every method, and add the runs on these settings",
    )
    parser.add_argument(
        "--check", action="store_true", help="add nothing; compare the runs of the experiment with those of the paper"
    )
    options = parser.parse_args()
    os.environ["BBD_OUT"] = str(options.output.resolve())  # paths.py reads it when it is imported
    from blindbydesign.core.world import DATASETS, NEW
    from blindbydesign.runs import runner, schedule, tasks

    if options.selected:
        from blindbydesign.analysis.select_settings import select

        for graph in schedule.GRAPHS:
            try:
                select(graph)
            except FileNotFoundError as error:
                raise SystemExit(
                    f"{error.filename or error} is missing. --selected needs the finished runs of all settings; work off the queue first."
                ) from None
    paper, present = (
        schedule.names(),
        {
            n.split("__", 1)[1]
            for folder in runner.FOLDERS[:3]
            if folder.exists()
            for n in os.listdir(folder)
            if n != "STOP"
        },
    )
    if options.check:
        missing, other = sorted(set(paper) - present), sorted(present - set(paper))
        print(
            f"{len(paper)} runs in the paper, {len(present)} here; missing {len(missing)} {missing[:5]}, others {len(other)} {other[:5]}"
        )
        return int(bool(missing or other))
    if options.names:
        unknown = sorted({n.split("__")[0] for n in options.names} - set(tasks.TASKS))
        if unknown:
            raise SystemExit(f"There is no task {unknown[0]!r}. The tasks are: {', '.join(sorted(tasks.TASKS))}")
        graphs = {g + end for g in DATASETS for end in ("", NEW)}
        for name in options.names:
            task, *arguments = name.split("__")
            if task != "case" and arguments and arguments[0] not in graphs:
                raise SystemExit(f"{name}: there is no graph {arguments[0]!r}. Graphs: {', '.join(DATASETS)}")
        wanted = {n: paper.get(n, 50) for n in options.names}
    else:
        wanted = {n: p for n, p in paper.items() if not options.matching or n.startswith(options.matching)}
        if not wanted:
            raise SystemExit(f"no run of the paper begins with {options.matching!r}")
    new = {n: p for n, p in wanted.items() if n not in present}
    runner.add(f"{p:03d}__{n}" for n, p in new.items())
    print(
        f"{len(new)} runs queued, {len(wanted) - len(new)} were there already. Next: python scripts/run_queue.py --output {options.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
