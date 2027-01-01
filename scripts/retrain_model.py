"""Train one of the archived models again from scratch and compare it with the archived one.

    python scripts/retrain_model.py <graph> <split> <group>        # for example: bitcoinalpha 0 0

graph: bitcoinotc or bitcoinalpha; split: 0 or 1; group: the group of nodes that is left out, 0 to 4, or 9 for the original model, which is trained
on all nodes. The command works in a temporary folder. One model takes three to five minutes on one CPU core.
"""

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("graph", choices=("bitcoinotc", "bitcoinalpha"))
    parser.add_argument("split", type=int, choices=(0, 1))
    parser.add_argument("group", type=int, choices=(0, 1, 2, 3, 4, 9))
    o = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        os.environ["BBD_OUT"] = folder  # paths.py reads it when it is imported
        import numpy as np
        import torch

        from blindbydesign.paths import ARCHIVE
        from blindbydesign.runs import tasks

        torch.set_num_threads(1)
        name, start = Path("models") / o.graph / "N" / f"s{o.split:03d}_g{o.group}.npz", time.time()
        tasks.train(o.graph, "N", o.split, o.group)
        with np.load(ARCHIVE / name) as a, np.load(Path(folder) / name) as b:
            same = all(np.array_equal(a[k], b[k]) for k in ("flat", "logits"))
            far = float(np.abs(a["logits"] - b["logits"]).max())
    print(
        f"{o.graph}, split {o.split}, group {o.group}: trained in {time.time() - start:.0f} s, "
        + ("the same as the archived model, bit by bit" if same else f"largest difference of a trust logit {far:.2g}")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
