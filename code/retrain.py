"""Train one stored model again from scratch and compare it with the stored one.

    python code/retrain.py <graph> <split> <group>

graph: bitcoinotc or bitcoinalpha; split: 0 or 1; group: the group of nodes that is left out, 0 to 4, or 9 for the model that is trained on
all nodes. Works in a temporary folder. One model takes about three to five minutes on one CPU core.
"""
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

graph, split, group = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
name = Path("models") / graph / "N" / f"s{split:03d}_g{group}.npz"
stored = Path(__file__).resolve().parents[1] / "out" / name
if not stored.exists():
    raise SystemExit(f"{name} is not among the stored models")
with tempfile.TemporaryDirectory() as folder:
    os.environ["PANEL_OUT"] = folder  # world.py reads it when it is imported
    import torch

    import tasks

    torch.set_num_threads(1)
    start = time.time()
    tasks.train(graph, "N", split, group)
    with np.load(stored) as a, np.load(Path(folder) / name) as b:
        same = all(np.array_equal(a[k], b[k]) for k in ("flat", "logits"))
        far = float(np.abs(a["logits"] - b["logits"]).max())
print(f"{graph}, split {split}, group {group}: trained in {time.time() - start:.0f} s, "
      + ("the same as the stored model, bit by bit" if same else f"largest difference of a trust logit {far:.2g}"))
