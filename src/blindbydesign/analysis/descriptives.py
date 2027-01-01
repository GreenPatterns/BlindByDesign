"""Descriptive numbers of the graphs and of the audited nodes (Section 5), written to <dataset>_describe.json."""

import json
import sys

import numpy as np

from blindbydesign.analysis.reproduction import GRAPHS
from blindbydesign.attacks.partner_search import Target
from blindbydesign.core.world import GROUPS, SPLITS, World
from blindbydesign.paths import RESULTS


def centering_keeps(w: World, has: np.ndarray) -> float:
    """Share of a real trace that class centering leaves, over the nodes `has` with edges of one label (last paragraph of Appendix D), mean over the splits."""
    shares = np.array([[(w.groups(s)[has] == g).mean() for g in range(GROUPS)] for s in range(SPLITS["N"])])
    return float((GROUPS / (GROUPS - 1) * (1 - (shares**2).sum(1))).mean())


def describe(ds: str) -> None:
    """Counts of nodes, edges, partners and groups for one graph."""
    w = World(ds)
    owned = w.owner >= 0
    per_user = lambda mask: np.array([(mask & (w.owner == u)).sum() for u in w.users])
    trained, late = per_user(owned & w.trained), per_user(owned & ~w.trained)
    trust, distrust = per_user(owned & w.trained & (w.trust == 1)), per_user(owned & w.trained & (w.trust == 0))
    degree = np.bincount(np.r_[w.src, w.dst], minlength=w.n)[w.users]
    stranger = [Target(w, int(u), 0, False) for u in w.users]
    half = [Target(w, int(u), 0, True) for u in w.users]
    search, search_half = (
        [Target(w, int(u), 0, known, wanted=0) for u in w.users] for known in (False, True)
    )  # distrust partners
    group_share = np.array([(~w.without(w.members(s, g))).mean() for s in range(SPLITS["N"]) for g in range(GROUPS)])
    out = {
        "nodes": int(np.unique(np.r_[w.src, w.dst]).size),
        "node_slots": int(w.n),
        "edges": len(w.src),
        "distrust_share": float((w.trust == 0).mean()),
        "parameters": sum(p.numel() for p in w.initial_model(0).parameters()),
        "clients": len(w.clients),
        "snapshots": {int(c): int(n) for c, n in w.n_shots.items()},
        "edges_per_client": {int(c): int((w.client == c).sum()) for c in w.clients},
        "trained_edges": int(w.trained.sum()),
        "audited_users": len(w.users),
        "degree": [int(degree.min()), float(np.median(degree)), int(degree.max())],
        "users_degree_4_to_20": int(((degree >= 4) & (degree <= 20)).sum()),
        "audited_edges_trained": int((owned & w.trained).sum()),
        "audited_edges_never": int((owned & ~w.trained).sum()),
        "edges_between_audited": int((w.touches & ~owned).sum()),
        "audited_trust_trained": int(trust.sum()),
        "audited_distrust_trained": int(distrust.sum()),
        "touching_share": float(w.touches.mean()),
        "users_trained": int((trained > 0).sum()),
        "users_never": int((late > 0).sum()),
        "users_both": int(((trained > 0) & (late > 0)).sum()),
        "users_trust": int((trust > 0).sum()),
        "users_distrust": int((distrust > 0).sum()),
        "users_trust_and_distrust": int(((trust > 0) & (distrust > 0)).sum()),
        "stranger_users": sum(t.usable for t in stranger),
        "stranger_partners": int(sum(len(t.positives) for t in stranger if t.usable)),
        "acquaintance_users": sum(t.usable for t in half),
        "acquaintance_partners": int(sum(len(t.positives) for t in half if t.usable)),
        **{
            f"search_{name}_{what}": n
            for name, targets in (("stranger", search), ("acquaintance", search_half))
            for what, n in (
                ("users", sum(t.usable for t in targets)),
                ("partners", int(sum(len(t.positives) for t in targets if t.usable))),
            )
        },
        "group_sizes": sorted({len(w.members(0, g)) for g in range(GROUPS)}),
        "centering_keeps": {"trust": centering_keeps(w, trust > 0), "distrust": centering_keeps(w, distrust > 0)},
        "search_stranger_received": int(sum((~t.given).sum() for t in search if t.usable)),
        "search_stranger_given": int(
            sum(t.given.sum() for t in search if t.usable)
        ),  # partners whom the user distrusted; the others only distrusted the user
        "edges_leaving_with_group": {
            "mean": float(group_share.mean()),
            "smallest": float(group_share.min()),
            "largest": float(group_share.max()),
        },
        "edges_never_in_a_loss": int((~w.trained).sum()),
        "class_weight_ratio": float((w.trained & (w.trust == 1)).sum() / (w.trained & (w.trust == 0)).sum()),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{ds}_describe.json").write_text(json.dumps(out, indent=1))
    print(ds, json.dumps(out))


if __name__ == "__main__":
    for graph in sys.argv[1:] or GRAPHS:
        describe(graph)
