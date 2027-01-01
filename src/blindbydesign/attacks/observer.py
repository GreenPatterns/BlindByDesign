"""An adversary who knows with whom and when a deleted user dealt, but not the ratings (the observer; S9 in docs/PLAN.md).

The adversary puts all edges of the user back and gives each of them the same rating, trust. The input then says nothing
about the true ratings, and the trust logit of an edge under the released model can be compared with that of a reference.
"""

from __future__ import annotations

import numpy as np
import torch

from blindbydesign.core.world import World
from blindbydesign.models.fast_trainer import Backbone, label_maps, make_shot, spectral, structure


class RatingReader:
    """Trust logit of the trained edges of every audited user who gave or got both kinds of ratings."""

    def __init__(self, world: World, dtype: torch.dtype = torch.float32) -> None:
        w, self.world = world, world
        both = [u for u in w.users if len(set(w.trust[(w.owner == u) & w.trained])) == 2]
        self.rows = np.flatnonzero(np.isin(w.owner, both) & w.trained)
        pairs = np.column_stack([w.src, w.dst])
        self.parts = []
        for client, rows in w.graph(np.ones(len(w.src), bool)).items():
            rows = rows[:-1]  # trained edges are read on the input of the last training step
            shots = [make_shot(pairs[r], w.trust[r], dtype) for r in rows]
            nodes = np.unique(pairs[np.concatenate(rows)])
            place = [torch.from_numpy(np.searchsorted(nodes, s.nodes.numpy())) for s in shots]
            readers = []
            for u in both:
                at = np.flatnonzero((w.owner[self.rows] == u) & (w.client[self.rows] == client))
                if not len(at):
                    continue
                changed = {}
                for t, r in enumerate(rows):
                    hidden = ((w.src[r] == u) | (w.dst[r] == u)) & (w.trust[r] == 0)
                    if hidden.any():
                        changed[t] = make_shot(pairs[r], np.where(hidden, 1, w.trust[r]), dtype)
                ends, place_in = np.unique(pairs[self.rows[at]], return_inverse=True)
                readers.append(
                    (
                        at,
                        torch.from_numpy(np.searchsorted(nodes, ends)),
                        torch.from_numpy(place_in.reshape(-1, 2)),
                        changed,
                    )
                )
            self.parts.append((torch.from_numpy(nodes), place, shots, readers))

    @torch.no_grad()
    def __call__(self, b: Backbone, p: dict, features: torch.Tensor) -> np.ndarray:
        out = np.full(len(self.rows), np.nan)
        head = p["regression_weights"][:, 1] - p["regression_weights"][:, 0]
        half, labels = len(head) // 2, label_maps(p, b.n_layers)
        for nodes, place, shots, readers in self.parts:
            h0 = spectral(p, "structural_layer.initial_node_mapper", features[nodes])
            isolated = b.isolated(p, nodes)
            state = lambda t, shot: isolated.index_put((place[t],), structure(p, h0[place[t]], shot, labels))
            sequence = torch.stack([state(t, s) for t, s in enumerate(shots)], 1)
            for at, need, ends, changed in readers:
                mine = sequence[need].clone()
                for t, shot in changed.items():
                    mine[:, t] = state(t, shot)[need]
                z = b.final(p, mine)
                out[at] = (z[ends[:, 0]] @ head[:half] + z[ends[:, 1]] @ head[half:]).double().numpy()
        return out
