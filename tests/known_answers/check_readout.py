"""The edge reader and the planted scorer against the project's own forward pass, in double precision.

python tests/known_answers/check_readout.py <dataset> edges|isolated|known <user position> <candidates per client> [operators]

With `operators`, the model carries GNNDelete's deletion operators (random ones, on random nodes), and the
reference is the wrapper of the paper's earlier runs, unlearning/gnndelete_reference.py.
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from blindbydesign.core.world import World  # noqa: E402
from blindbydesign.models import fast_trainer as ft  # noqa: E402
from blindbydesign.models.readout import EdgeReader, Planter  # noqa: E402
from blindbydesign.paths import TEST_MODELS  # noqa: E402

torch.set_num_threads(1)
world, what, operators = World(sys.argv[1]), sys.argv[2], sys.argv[-1] == "operators"
model = world.initial_model(0)
model.load_state_dict(torch.load(TEST_MODELS / f"{sys.argv[1]}_seed42_base.pt", map_location="cpu", weights_only=True))
b = ft.Backbone(model)
torch.float, torch.FloatTensor, torch.Tensor.float = torch.float64, torch.DoubleTensor, torch.Tensor.double
model = model.double()
flat, pairs = b.flatten(model.state_dict()), np.column_stack([world.src, world.dst])
params = b.named(flat)
if operators:
    from blindbydesign.unlearning.gnndelete_reference import GNNDeleteModel  # noqa: E402

    draw = torch.Generator().manual_seed(1)
    masks = [torch.rand(world.n, generator=draw) < share for share in (0.3, 0.5, 0.7)]
    model = GNNDeleteModel(model, masks).double()
    with torch.no_grad():
        for layer in model.structural_layer.dels:
            d = layer.deletion_weight.shape[0]
            layer.deletion_weight.copy_(
                0.5 * torch.eye(d, dtype=torch.float64) + 0.2 * torch.randn(d, d, generator=draw, dtype=torch.float64)
            )
    params["operators"] = [(m, layer.deletion_weight.detach()) for m, layer in zip(masks, model.structural_layer.dels)]
head = (model.regression_weights[:, 1] - model.regression_weights[:, 0]).detach()


@torch.no_grad()
def project(rows: list[np.ndarray], stop: int, extra: tuple | None = None) -> torch.Tensor:
    """Embeddings from the project's forward pass; `extra` = (snapshot, source, target, trust)."""
    edges, labels = [pairs[r] for r in rows], [np.column_stack([world.trust[r], 1 - world.trust[r]]) for r in rows]
    if extra:
        t, a, c, y = extra
        edges[t], labels[t] = np.vstack([edges[t], [[a, c]]]), np.vstack([labels[t], [[y, 1 - y]]])
    return model(edges, labels, stop)


if what == "edges":
    keep = np.ones(len(world.src), bool)
    features = world.features(keep, 42, torch.float64)
    model.set_features(features)
    ours = EdgeReader(world, keep, torch.float64)(b, params, features)
    worst = 0.0
    for rows in world.graph(keep).values():
        every = np.concatenate(rows)
        for view, stop in enumerate((len(rows) - 1, len(rows))):
            z = project(rows, stop)
            theirs = torch.cat([z[world.src[every]], z[world.dst[every]]], 1) @ head
            worst = max(worst, float(np.abs(ours[view, every] - theirs.numpy()).max()))
    print(
        sys.argv[1],
        "edge reader",
        "with operators" * operators,
        ": largest difference %.1e over %d edges, logits span %.1f to %.1f"
        % (worst, len(world.src), ours.min(), ours.max()),
    )
    raise SystemExit(int(worst > 1e-12))
else:
    user = int(world.users[int(sys.argv[3])])
    mine = (world.src == user) | (world.dst == user)
    partner = np.where(world.src == user, world.dst, world.src)
    near = np.unique(partner[mine])
    hidden = near[1::2] if what == "known" else near  # with "known" every other neighbor stays in the graph
    keep = ~(mine & np.isin(partner, hidden))
    ghost = what == "isolated"
    features = world.features(keep, 42, torch.float64)
    rng, sites, candidates = np.random.default_rng(0), [], []
    outsiders = np.setdiff1d(np.unique(pairs), np.append(near, user))
    for client in world.clients:  # a few hidden neighbors and outsiders, planted at random and at their own snapshots
        for v in np.r_[rng.choice(hidden, 1), rng.choice(outsiders, int(sys.argv[4]) - 1, replace=False)]:
            active = np.unique(world.snap[(world.client == client) & keep & ((world.src == v) | (world.dst == v))])
            candidates.append(int(v))
            sites.append((client, int(rng.choice(active)) if len(active) else int(rng.integers(world.n_shots[client]))))
    candidates, sites, p = np.array(candidates), np.array(sites), params
    planter = Planter(world, keep, user, candidates, sites, torch.float64)
    states = planter.states(b, p, features)
    if ghost:
        features = features.clone()
        features[user] = torch.from_numpy(rng.normal(size=world.width))
    model.set_features(features)
    graph, worst = world.graph(keep), 0.0
    for trust in (True, False):
        ours = planter.read(b, p, states, features[user] if ghost else None, trust)
        theirs = []
        for v, (client, t) in zip(candidates, sites):
            z = project(graph[client], world.n_shots[client], (t, user, v, int(trust)))
            theirs.append([float(torch.cat([z[user], z[v]]) @ head), float((z[user] ** 2).sum() + (z[v] ** 2).sum())])
        d = np.abs(ours[:2].T - np.array(theirs)).max(0)
        worst = max(worst, *d)
        print(
            sys.argv[1],
            what,
            "with operators" * operators,
            "user",
            user,
            "edges left",
            int((mine & keep).sum()),
            "planted",
            "trust" if trust else "distrust",
            len(candidates),
            "candidates: largest difference in logit %.1e, squared norm %.1e; logits span %.2f" % (*d, np.ptp(ours[0])),
            flush=True,
        )
    raise SystemExit(int(worst > 1e-12))
