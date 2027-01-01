"""Work off the queue of an experiment, one run per CPU core.

    python scripts/run_queue.py --output runs/full --workers 32                       # until the queue has been empty for 10 minutes
    python scripts/run_queue.py --output runs/full --workers 32 --join 600            # help a pool on another machine for 600 minutes (shared folder)
    python scripts/run_queue.py --output runs/full --status
    touch runs/full/queue/STOP                                                        # stop after the current runs

Start the command again to continue after a stop or a crash: open runs go back to the queue, finished ones are not repeated. A run that fails moves to
failed/ with its error. To repeat it, move its file back to queue/. Training one model takes about 290 seconds on BitcoinOTC and 200 on BitcoinAlpha.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="folder of the experiment")
    parser.add_argument(
        "--workers",
        type=int,
        default=len(os.sched_getaffinity(0)),
        help="runs at the same time, one core and up to 3 GB of memory each (default: all cores)",
    )
    parser.add_argument(
        "--idle",
        type=float,
        default=10,
        metavar="MINUTES",
        help="a worker stops after so many minutes without work (default: %(default)s)",
    )
    parser.add_argument(
        "--join",
        type=float,
        metavar="MINUTES",
        help="join a pool that is already running on this folder, and take no new run after so many minutes",
    )
    parser.add_argument("--status", action="store_true", help="only count the runs")
    options = parser.parse_args()
    os.environ["BBD_OUT"] = str(options.output.resolve())  # paths.py reads it when it is imported
    from blindbydesign.runs import runner

    if not options.status:
        if (runner.QUEUE / "STOP").exists():
            raise SystemExit(f"{options.output}/queue/STOP exists. Delete this file to start again.")
        if not runner.waiting() and not (runner.RUNNING.exists() and os.listdir(runner.RUNNING)):
            raise SystemExit(f"{options.output} has no runs waiting. Add some with scripts/queue_runs.py.")
        runner.start(options.workers, options.idle, options.join)
    for folder in runner.FOLDERS:
        print(f"{folder.name:8s} {len([n for n in os.listdir(folder) if n != 'STOP']) if folder.exists() else 0}")
    return int(bool(runner.failed()))


if __name__ == "__main__":
    raise SystemExit(main())
