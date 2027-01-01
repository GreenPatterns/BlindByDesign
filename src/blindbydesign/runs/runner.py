"""Workers that take runs from the queue of an experiment (folder BBD_OUT) until it stays empty. scripts/run_queue.py starts them.

A run is an empty file queue/<priority>__<task>__<argument>__... . It moves to running/, then to done/ with its running time, or to
failed/ with the traceback. A run that waits for the result of another one goes back to the queue. Workers restart themselves between
runs when the code changes. The file queue/STOP ends all workers after their current run.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from blindbydesign.paths import SRC, run_folder

PACKAGE = SRC / "blindbydesign"
COMMAND = [sys.executable, "-m", "blindbydesign.runs.runner"]
# keep freed memory in the process: page faults cost a third of the running time otherwise
MALLOC = {"MALLOC_MMAP_MAX_": "0", "MALLOC_TRIM_THRESHOLD_": str(8 << 30), "MALLOC_TOP_PAD_": str(128 << 20)}
QUEUE, RUNNING, DONE, FAILED = FOLDERS = tuple(run_folder() / d for d in ("queue", "running", "done", "failed"))


def code_state() -> tuple:
    return tuple(sorted((p.name, p.stat().st_mtime_ns) for p in PACKAGE.rglob("*.py")))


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
        os.execve(sys.executable, [*COMMAND, *sys.argv[1:]], {**os.environ, **MALLOC})
    import torch

    torch.set_num_threads(1)
    state, skip, last = (
        code_state(),
        {},
        time.time(),
    )  # read before the import, or a change during the import goes unnoticed
    from blindbydesign.runs import tasks

    while not (QUEUE / "STOP").exists() and time.time() < float(os.environ.get("POOL_UNTIL", "inf")):
        if code_state() != state:
            os.execv(sys.executable, [*COMMAND, *sys.argv[1:]])
        path = claim(skip)
        if path is None:
            if time.time() - last > 60 * minutes:
                return
            time.sleep(5)
            continue
        _, task, *args = path.name.split("__")
        if task not in tasks.TASKS:
            if os.environ.get("BBD_UNKNOWN") == path.name:
                path.write_text(f"There is no task {task!r}. The tasks are: {', '.join(sorted(tasks.TASKS))}\n")
                path.rename(FAILED / path.name)
                continue
            os.environ["BBD_UNKNOWN"] = (
                path.name
            )  # perhaps newer code that a shared file system does not show yet: try once more
            path.rename(QUEUE / path.name)
            time.sleep(5)
            os.execv(sys.executable, [*COMMAND, *sys.argv[1:]])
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


def add(names) -> int:
    """Put runs into the queue; returns how many."""
    QUEUE.mkdir(parents=True, exist_ok=True)
    count = 0
    for name in names:
        (QUEUE / name).touch()
        count += 1
    return count


def waiting() -> list[str]:
    return sorted(n for n in os.listdir(QUEUE) if n != "STOP") if QUEUE.exists() else []


def failed() -> list[str]:
    return sorted(os.listdir(FAILED)) if FAILED.exists() else []


def start(workers: int, minutes: float, until: float | None = None, report: bool = False) -> None:
    """Start the workers and wait for them. They stop after `minutes` without work. With `until`, they join a pool that is already running on
    the same folder: they leave its open runs alone and take no new run after that many minutes. With `report`, a line every minute says how many runs are done."""
    for folder in FOLDERS:
        folder.mkdir(parents=True, exist_ok=True)
    for left in [] if until else RUNNING.iterdir():  # a pool that was stopped leaves its open runs here
        left.rename(QUEUE / left.name)
    env = {
        **os.environ,
        **({"POOL_UNTIL": str(time.time() + 60 * until)} if until else {}),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONWARNINGS": "ignore",
        "PYTHONPATH": os.pathsep.join([str(SRC), os.environ.get("PYTHONPATH", "")]),
    }
    began, count, before = time.time(), len(waiting()), len(os.listdir(DONE))
    processes = [subprocess.Popen([*COMMAND, str(minutes)], env=env) for _ in range(workers)]
    lines = 0
    while any(process.poll() is None for process in processes):
        time.sleep(0.5)
        if report and time.time() - began > 60 * (lines + 1):
            lines += 1
            print(f"   {len(os.listdir(DONE)) - before} of {count} runs done after {60 * lines} s", flush=True)


if __name__ == "__main__":
    worker(float(sys.argv[1]))
