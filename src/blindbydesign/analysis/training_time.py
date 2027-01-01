"""Mean time of one training run of the main analysis (Section 8), from the running times that the workers write. Writes training_time.json.

Every run used one CPU core. The running times of the paper's runs are not part of this repository, so their summary is stored in
results/scores/packed/training_time.json.
"""

from __future__ import annotations

import json
import re

from blindbydesign.analysis.reproduction import GRAPHS
from blindbydesign.core.world import GROUPS, SPLITS
from blindbydesign.paths import OUT, RESULTS


def main() -> None:
    kept = OUT / "packed/training_time.json"
    RESULTS.mkdir(parents=True, exist_ok=True)
    if kept.exists():
        (RESULTS / "training_time.json").write_bytes(kept.read_bytes())
        return
    out = {}
    for graph in GRAPHS:
        logs = [
            log
            for split in range(SPLITS["N"])
            for group in range(GROUPS)
            for log in (OUT / "done").glob(f"[0-9][0-9][0-9]__train__{graph}__N__{split}__{group}")
        ]  # the number is the priority
        if logs:
            times = [float(re.match(r"([\d.]+) s", log.read_text())[1]) for log in logs]
            out[graph] = {
                "models": len(times),
                "seconds_per_model": sum(times) / len(times),
                "core_hours": sum(times) / 3600,
            }
    (RESULTS / "training_time.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
