"""The rating reader against the edge reader on a graph whose ratings were overwritten, in double precision.

python tests/known_answers/check_observer.py <dataset> <first user position> <step>
"""

import sys
from copy import copy
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from blindbydesign.attacks.observer import RatingReader  # noqa: E402
from blindbydesign.core.world import World  # noqa: E402
from blindbydesign.models import fast_trainer as ft  # noqa: E402
from blindbydesign.models.readout import EdgeReader  # noqa: E402
from blindbydesign.paths import TEST_MODELS  # noqa: E402

torch.set_num_threads(1)
w = World(sys.argv[1])
model = w.initial_model(0)
model.load_state_dict(torch.load(TEST_MODELS / f"{sys.argv[1]}_seed42_base.pt", map_location="cpu", weights_only=True))
b = ft.Backbone(model)
b.pattern = b.pattern
p = {k: v.double() for k, v in b.named(b.flatten(model.state_dict())).items()}
features = w.features(np.ones(len(w.src), bool), 42, torch.float64)
r = RatingReader(w, torch.float64)
ours = r(b, p, features)
assert np.isfinite(ours).all()
plain = EdgeReader(w, None, torch.float64)(b, p, features)[0]
worst, moved, users = 0.0, 0.0, np.unique(w.owner[r.rows])
for u in users[int(sys.argv[2]) :: int(sys.argv[3])]:
    other = copy(w)
    mine = (w.src == u) | (w.dst == u)
    other.trust = np.where(mine, 1, w.trust)
    theirs = EdgeReader(other, None, torch.float64)(b, p, features)[0]
    at = np.flatnonzero(w.owner[r.rows] == u)
    worst = max(worst, float(np.abs(ours[at] - theirs[r.rows[at]]).max()))
    moved = max(moved, float(np.abs(ours[at] - plain[r.rows[at]]).max()))
print(
    sys.argv[1],
    "users",
    len(users),
    "edges",
    len(r.rows),
    "distrust",
    int((w.trust[r.rows] == 0).sum()),
    "largest difference %.1e; hiding the ratings moves a logit by up to %.2f" % (worst, moved),
)
raise SystemExit(int(worst > 1e-9))
