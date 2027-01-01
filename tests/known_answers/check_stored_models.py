"""The stored models give the stored scores: reads the models of the first splits and compares with the packed scores.

python tests/known_answers/check_stored_models.py <dataset>       needs models/ and packed/ in $BBD_OUT (the artifact has both)
"""

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from blindbydesign.core.world import World, feature_seed  # noqa: E402
from blindbydesign.models import fast_trainer as ft  # noqa: E402
from blindbydesign.models.readout import EdgeReader  # noqa: E402
from blindbydesign.paths import OUT  # noqa: E402

dataset = sys.argv[1]
w = World(dataset)
backbone, reader, worst, files = (
    ft.Backbone(w.initial_model(0)),
    EdgeReader(w),
    0.0,
    sorted((OUT / "models" / dataset / "N").glob("s*_g*.npz")),
)
for f in files:
    split, group = int(f.stem[1:4]), int(f.stem.split("_g")[1])
    features = w.features(np.ones(len(w.src), bool), feature_seed(split))
    logits = reader(backbone, backbone.named(torch.from_numpy(np.load(f)["flat"])), features)
    with np.load(OUT / "packed" / f"{dataset}_N{'_g9' if group == 9 else ''}.npz") as z:
        stored = z["logits"][list(z["splits"]).index(split), list(z["groups"]).index(group)]
        worst = max(worst, float(np.abs(logits[z["view"], z["rows"]] - stored).max()))
print(f"{dataset}: {len(files)} stored models, largest difference of a trust logit {worst:.1e}")
raise SystemExit(not files or worst > 1e-3)
