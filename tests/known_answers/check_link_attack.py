"""The link attack's scores against the project's own forward pass, in double precision.

python tests/known_answers/check_link_attack.py <dataset> <group> [operators]
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from blindbydesign.attacks import link_attack as linkattack  # noqa: E402
from blindbydesign.core.world import World, feature_seed  # noqa: E402
from blindbydesign.models import fast_trainer as ft  # noqa: E402
from blindbydesign.paths import TEST_MODELS  # noqa: E402

torch.set_num_threads(1)
w, group = World(sys.argv[1]), int(sys.argv[2])
model = w.initial_model(0)
model.load_state_dict(torch.load(TEST_MODELS / f"{sys.argv[1]}_seed42_base.pt", map_location="cpu", weights_only=True))
b = ft.Backbone(model)
ours = linkattack.DeletedGraph(w, 0, group)  # single precision by default; switch its tensors to double
ours.features = torch.from_numpy(w.feature_parts(w.without(w.members(0, group)), feature_seed(0))[0]).double()
pairs = np.column_stack([w.src, w.dst])
keep = w.without(w.members(0, group))
ours.parts = [
    (n, p, [ft.make_shot(pairs[r], w.trust[r], torch.float64) for r in rows])
    for (n, p, _), rows in zip(ours.parts, w.graph(keep).values())
]
torch.float, torch.FloatTensor, torch.Tensor.float = torch.float64, torch.DoubleTensor, torch.Tensor.double
model = model.double()
params = b.named(b.flatten(model.state_dict()))
if sys.argv[-1] == "operators":
    from blindbydesign.unlearning.gnndelete_reference import GNNDeleteModel  # noqa: E402

    draw = torch.Generator().manual_seed(1)
    masks = [torch.rand(w.n, generator=draw) < share for share in (0.3, 0.5, 0.7)]
    model = GNNDeleteModel(model, masks).double()
    with torch.no_grad():
        for layer in model.structural_layer.dels:
            d = layer.deletion_weight.shape[0]
            layer.deletion_weight.copy_(
                0.5 * torch.eye(d, dtype=torch.float64) + 0.2 * torch.randn(d, d, generator=draw, dtype=torch.float64)
            )
    params["operators"] = [(m, layer.deletion_weight.detach()) for m, layer in zip(masks, model.structural_layer.dels)]
head = (model.regression_weights[:, 1] - model.regression_weights[:, 0]).detach()
model.set_features(ours.features)
worst = 0.0
for user in w.members(0, group)[[0, -1]]:
    table, _ = ours.scores(b, params, int(user))
    for row, rows in zip(table, w.graph(keep).values()):
        with torch.no_grad():
            z = model(
                [pairs[r] for r in rows], [np.column_stack([w.trust[r], 1 - w.trust[r]]) for r in rows], len(rows)
            )
        theirs = z[int(user)] @ head[: len(head) // 2] + z @ head[len(head) // 2 :]
        worst = max(worst, float(np.abs(row - theirs.numpy()).max()))
print(
    sys.argv[1],
    "group",
    group,
    sys.argv[3:],
    "largest difference %.1e, logits span %.1f to %.1f" % (worst, table.min(), table.max()),
)
raise SystemExit(int(worst > 1e-9))
