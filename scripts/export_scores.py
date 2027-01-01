"""Write the scores behind the main analysis as plain files, so that they can be checked without our code.

    python scripts/export_scores.py <graph> <output folder>

edges.csv   one line per audited edge: node, label (1 trust, 0 distrust), kind (trained: in the loss of the models that hold the node; later: never in a loss)
groups.csv  one line per split, one column per audited node: the group of the node, 0 to 4
logits.npy  trust logits, shape (splits, 5 models, edges), edges in the order of edges.csv; model m was trained without the edges of group m
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from blindbydesign.analysis.planned import complete, logits  # noqa: E402
from blindbydesign.core.world import DATASETS, GROUPS, SPLITS, World  # noqa: E402
from blindbydesign.paths import OUT  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("graph", choices=DATASETS)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    w, target = World(options.graph), options.output
    target.mkdir(parents=True, exist_ok=True)
    folder = OUT / "models" / w.dataset / "N"
    splits, rows = complete(folder, SPLITS["N"], range(GROUPS)), np.flatnonzero(w.owner >= 0)
    both = logits(folder, splits, range(GROUPS))  # (splits, models, views, edges)
    np.save(
        target / "logits.npy", np.where(w.trained[rows], both[:, :, 0, rows], both[:, :, 1, rows]).astype(np.float32)
    )
    with open(target / "edges.csv", "w", newline="") as f:
        csv.writer(f).writerows(
            [
                ("node", "label", "kind"),
                *((int(w.owner[i]), int(w.trust[i]), "trained" if w.trained[i] else "later") for i in rows),
            ]
        )
    with open(target / "groups.csv", "w", newline="") as f:
        csv.writer(f).writerows([w.users.tolist(), *(w.groups(s).tolist() for s in splits)])
    print(f"{w.dataset}: {len(splits)} splits, {len(w.users)} nodes, {len(rows)} edges in {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
