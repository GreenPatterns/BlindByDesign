"""Mean time of one training run of the main analysis, from the log of the task queue. Writes out/results/training_time.json.

    python analysis/training_time.py

Every run used one CPU core. The log of the queue is not part of the artifact. There, the script copies the stored result.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("PANEL_OUT", HERE.parent / "out")) / "results"
kept = RESULTS.parent / "packed/training_time.json"
if not (HERE.parent / "done").exists() and kept.exists():
    (RESULTS / "training_time.json").write_bytes(kept.read_bytes())
    raise SystemExit
out = {}
for graph in ("bitcoinotc", "bitcoinalpha"):
    times = []
    for split in range(96):
        for group in range(5):  # the models of the primary test
            log, = (HERE.parent / "done").glob(f"[0-9][0-9][0-9]__train__{graph}__N__{split}__{group}")  # the number is the priority
            times.append(float(re.match(r"([\d.]+) s", log.read_text())[1]))
    out[graph] = {"models": len(times), "seconds_per_model": sum(times) / len(times), "core_hours": sum(times) / 3600}
(RESULTS / "training_time.json").write_text(json.dumps(out, indent=1))
print(out)
