"""The adversaries on the exact current graph (current.py).

python tests/known_answers/check_current_graph.py <dataset> <split> <user positions, comma separated>

1. If only the user's own edges are missing, all four readings equal the stored files of the planned readings.
2. For the exact current graph: no edge of the group is in the input except those that the adversary adds.
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from blindbydesign.attacks.current_graph import audit, audited_rows  # noqa: E402
from blindbydesign.attacks.partner_search import Target, pair_auc  # noqa: E402
from blindbydesign.core.world import GROUPS  # noqa: E402
from blindbydesign.paths import OUT  # noqa: E402
from blindbydesign.runs.tasks import backbone, load, model_path, named, world  # noqa: E402

torch.set_num_threads(1)
data, split, users = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")]
w, b = world(data), backbone(data)
stored = [load(model_path(data, "N", split, g)) for g in range(GROUPS)]
models = [named(data, s) for s in stored]

found = audit(w, b, split, models, users, alone=True)
rows = audited_rows(w)
mine = np.isin(w.owner[rows], w.users[users])
insider = np.stack([s["logits"][0, rows] for s in stored])
worst = np.abs(found["insider"] - insider)[:, mine].max()
print(f"insider: {mine.sum()} edges, largest difference to the stored logits {worst:.1e}")
assert worst < 2e-4
rated = np.load(OUT / "rating" / data / "N" / f"s{split:03d}.npz")
at = np.flatnonzero(np.isin(rows, rated["rows"]) & mine)
worst = (
    np.abs(found["observer"][:, at] - rated["logits"][:, np.searchsorted(rated["rows"], rows[at])]).max()
    if len(at)
    else 0.0
)
assert (
    np.isfinite(found["observer"][:, at]).all()
    and np.isnan(found["observer"][:, np.setdiff1d(np.flatnonzero(mine), at)]).all()
)
print(f"observer: {len(at)} edges, largest difference to the stored logits {worst:.1e}")
assert worst < 2e-4
planned = np.load(OUT / "attack" / data / "N" / f"s{split:03d}.npz")
for name, key in (("stranger", "none_logit"), ("acquaintance", "half_logit")):
    gaps = [np.abs(pair_auc(*found[name][i]) - planned[key][i][1:]).max() for i in found[name]]
    print(f"{name}: {len(gaps)} users, largest difference to the stored AUCs {max(gaps, default=0):.1e}")
    assert set(found[name]) == {i for i in users if np.isfinite(planned[key][i]).all()} and max(gaps, default=0) < 2e-4

group = w.groups(split)
for i in users:
    user, gone = int(w.users[i]), w.users[group == group[i]]
    for known in (False, True):
        t = Target(w, user, split, known, gone)
        if t.usable:
            left = np.flatnonzero(t.keep & (np.isin(w.src, gone) | np.isin(w.dst, gone)))
            assert (w.owner[left] == user).all() and (known or not len(left))
            assert (t.keep | (np.isin(w.src, gone) | np.isin(w.dst, gone))).all()
print("the input on the exact current graph holds no other edge of the group")
