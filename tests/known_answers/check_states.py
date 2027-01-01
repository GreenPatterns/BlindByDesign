"""The loss of GNNDelete's code (unlearn.state_terms), on the stored model of split 0.

python tests/known_answers/check_states.py <graph>
1. Without operators the state after the last layer is the state that the model itself computes.
2. The loss and its gradient equal a plain re-computation with one loop per node, for random operators.
3. The operators change only nodes that the masks name, and `epochs`, `lr` and `alpha` reach the method.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from blindbydesign.core.world import BASE, World  # noqa: E402
from blindbydesign.models import fast_trainer as ft  # noqa: E402
from blindbydesign.runs.tasks import backbone, feature_seed, model_path, weights  # noqa: E402
from blindbydesign.unlearning.methods import gnndelete, layer_states, request, state_terms  # noqa: E402

torch.set_num_threads(1)
w, b = World(sys.argv[1]), backbone(sys.argv[1])
r = request(w, b, weights(model_path(w.dataset, "N", 0, BASE)), w.members(0, 0), feature_seed(0), 0)
p0, pairs, gone = b.named(r.base), np.column_stack([w.src, w.dst]), ~r.keep
held = r.present & w.trained
reach, masks = np.isin(np.arange(w.n), np.r_[w.src[held & gone], w.dst[held & gone]]), []
for _ in range(b.n_layers):
    near = held & (reach[w.src] | reach[w.dst])
    reach = reach | np.isin(np.arange(w.n), np.r_[w.src[near], w.dst[near]])
    masks.append(torch.from_numpy(reach))
torch.manual_seed(0)
operators = [
    torch.eye(p0[f"structural_layer.conv_layers.{i}.weight"].shape[0])
    + 0.1 * torch.randn(2 * [p0[f"structural_layer.conv_layers.{i}.weight"].shape[0]])
    for i in range(b.n_layers)
]
for o in operators:
    o.requires_grad_(True)
p = {**p0, "operators": list(zip(masks, operators))}
terms, rng, shots, bad = state_terms(r, p0, masks, np.random.default_rng(7)), np.random.default_rng(7), 0, 0

for client, rows in w.graph(r.present).items():
    for every in rows[:-1]:
        stay, lost = every[r.keep[every]], every[gone[every]]
        shot = ft.make_shot(pairs[stay], w.trust[stay], nodes=np.unique(pairs[every]))
        first = ft.spectral(p0, "structural_layer.initial_node_mapper", r.after.features[shot.nodes])
        ours = [layer_states(r, q, shot) for q in (p0, p)]
        whole = [ft.structure(q, first, shot, ft.label_maps(q, b.n_layers)) for q in (p0, p)]
        bad += not all(torch.allclose(a[-1], c, atol=1e-6) for a, c in zip(ours, whole))
        outside = ~masks[0][shot.nodes]
        bad += not torch.equal(ours[0][0][outside], ours[1][0][outside])
        nodes = shot.nodes.numpy()
        ends = [int(np.flatnonzero(nodes == v)[0]) for v in np.r_[w.src[lost], w.dst[lost]]]
        drawn = rng.integers(len(nodes), size=len(ends))
        plain = torch.zeros(())
        for z, z0, mask in zip(ours[1], ours[0], masks):
            if ends:
                plain = plain + 0.3 * sum(((z[e] - z0[d]) ** 2).mean() for e, d in zip(ends, drawn)) / len(ends)
            hold = [k for k, v in enumerate(nodes) if k not in set(ends) and mask[v]]
            if hold:
                plain = plain + 0.7 * sum(((z[k] - z0[k]) ** 2).mean() for k in hold) / len(hold)
        value = terms[shots](p, 0.3)
        same = torch.allclose(value, plain, rtol=1e-4)
        if value.requires_grad:
            g1, g2 = (torch.autograd.grad(x, operators, retain_graph=True, allow_unused=True) for x in (value, plain))
            same &= all((a is None and c is None) or torch.allclose(a, c, rtol=1e-3, atol=1e-6) for a, c in zip(g1, g2))
        bad += not same
        shots += 1
bad += shots != len(terms)
print("client snapshots:", shots, "| mismatches:", bad)
runs = {
    k: gnndelete(r, states=True, **o)
    for k, o in {
        "two": {"epochs": 2},
        "three": {"epochs": 3},
        "fast": {"epochs": 3, "lr": 1e-2},
        "keep": {"epochs": 3, "alpha": 0.1},
        "identity": {"epochs": 1, "identity": True},
    }.items()
}
steps = (
    len(runs["two"]["history"]) == 2
    and len(runs["three"]["history"]) == 3
    and np.array_equal(runs["two"]["history"], runs["three"]["history"][:2])
)
differ = not np.array_equal(runs["three"]["history"], runs["fast"]["history"]) and not np.array_equal(
    runs["three"]["history"], runs["keep"]["history"]
)
start = np.array_equal(runs["identity"]["operator0"], np.eye(len(runs["identity"]["operator0"])))
print("options reach the method:", steps, differ, start)
raise SystemExit(int(bad > 0 or not (steps and differ and start)))
