"""Workers that take task files from ../queue until it stays empty.

    python pool.py <workers> <minutes without work before a worker stops> [<minutes>]

With a third number the pool joins one that is already running: it leaves ../running alone and takes no new task after
that many minutes.

A task file is empty and named <priority>__<task>__<argument>__... . It moves to ../running, then to ../done
with its running time, or to ../failed with the traceback. A task that is not ready goes back to the queue.
Workers restart themselves between tasks when the code changes. Creating ../queue/STOP ends the pool.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
# keep freed memory in the process: page faults cost a third of the running time otherwise
MALLOC = {"MALLOC_MMAP_MAX_": "0", "MALLOC_TRIM_THRESHOLD_": str(8 << 30), "MALLOC_TOP_PAD_": str(128 << 20)}
QUEUE, RUNNING, DONE, FAILED = (HERE.parent / d for d in ("queue", "running", "done", "failed"))


def code_state() -> tuple:
    return tuple(sorted((p.name, p.stat().st_mtime_ns) for p in HERE.glob("*.py")))


def claim(skip: dict[str, float]) -> Path | None:
    for name in sorted(os.listdir(QUEUE)):
        if name == "STOP" or skip.get(name, 0) > time.time():
            continue
        try:
            (QUEUE / name).rename(RUNNING / name)
            return RUNNING / name
        except FileNotFoundError:
            continue
    return None


def worker(minutes: float) -> None:
    if os.environ.get("MALLOC_MMAP_MAX_") != "0":  # glibc reads these at start-up only
        os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, **MALLOC})
    import torch

    torch.set_num_threads(1)
    state, skip, last = code_state(), {}, time.time()  # read before the import, or a change during the import goes unnoticed
    import tasks

    while not (QUEUE / "STOP").exists() and time.time() < float(os.environ.get("POOL_UNTIL", "inf")):
        if code_state() != state:
            os.execv(sys.executable, [sys.executable, *sys.argv])
        path = claim(skip)
        if path is None:
            if time.time() - last > 60 * minutes:
                return
            time.sleep(5)
            continue
        _, task, *args = path.name.split("__")
        if task not in tasks.TASKS:  # newer code that this node's file cache does not show yet
            path.rename(QUEUE / path.name)
            time.sleep(30)
            os.execv(sys.executable, [sys.executable, *sys.argv])
        start = time.time()
        try:
            tasks.TASKS[task](*[int(a) if a.lstrip("-").isdigit() else a for a in args])
            path.write_text(f"{time.time() - start:.1f} s\n")
            path.rename(DONE / path.name)
            last = time.time()
        except tasks.NotReady:
            skip[path.name] = time.time() + 60
            path.rename(QUEUE / path.name)
        except Exception:
            path.write_text(traceback.format_exc())
            path.rename(FAILED / path.name)


def main() -> None:
    if sys.argv[1] == "worker":
        worker(float(sys.argv[2]))
        return
    for folder in (QUEUE, RUNNING, DONE, FAILED):
        folder.mkdir(exist_ok=True)
    joins = len(sys.argv) > 3
    for left in [] if joins else RUNNING.iterdir():  # a pool that was stopped leaves its open tasks here
        left.rename(QUEUE / left.name)
    env = {**os.environ, **({"POOL_UNTIL": str(time.time() + 60 * float(sys.argv[3]))} if joins else {}), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    procs = [subprocess.Popen([sys.executable, str(HERE / "pool.py"), "worker", sys.argv[2]], env=env) for _ in range(int(sys.argv[1]))]
    for p in procs:
        p.wait()


if __name__ == "__main__":
    main()
