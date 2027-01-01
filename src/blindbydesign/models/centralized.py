"""Why does centralized training score lower than four clients? Both are scored here on the same edges.

The earlier runs scored snapshot t of a client from the client's snapshots before t. With one client that covers more
snapshots and more edges than with four, so the two numbers came from different test sets.
"""

from __future__ import annotations

import numpy as np
import torch

from blindbydesign.core.world import World
from blindbydesign.models import fast_trainer as ft


@torch.no_grad()
def next_snapshot_logits(w: World, b: ft.Backbone, p: dict, features: torch.Tensor) -> np.ndarray:
    """Trust logit of every edge from the snapshots of its client before the edge; NaN for the first two snapshots."""
    pairs, out = np.column_stack([w.src, w.dst]), np.full(len(w.src), np.nan)
    head = p["regression_weights"][:, 1] - p["regression_weights"][:, 0]
    half = len(head) // 2
    for rows in w.graph(np.ones(len(w.src), bool)).values():
        shots = [ft.make_shot(pairs[r], w.trust[r]) for r in rows]
        nodes = np.unique(pairs[np.concatenate(rows)])
        place = [torch.from_numpy(np.searchsorted(nodes, s.nodes.numpy())) for s in shots]
        sequence = b.sequence(p, features, torch.from_numpy(nodes), place, shots)
        for t in range(2, len(rows)):
            z = b.final(p, sequence[:, :t])
            s, d = (torch.from_numpy(np.searchsorted(nodes, pairs[rows[t], k])) for k in (0, 1))
            out[rows[t]] = ((z @ head[:half])[s] + (z @ head[half:])[d]).numpy()
    return out


def seen(w: World) -> np.ndarray:
    """Edges that the project's evaluation scores: both endpoints occur in earlier snapshots of the client."""
    out = np.zeros(len(w.src), bool)
    for rows in w.graph(np.ones(len(w.src), bool)).values():
        known = np.zeros(w.n, bool)
        for t, r in enumerate(rows):
            if t >= 2:
                out[r] = known[w.src[r]] & known[w.dst[r]]
            known[w.src[r]] = known[w.dst[r]] = True
    return out
