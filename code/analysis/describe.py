"""Descriptive numbers of the two graphs and of the audited users -> $PANEL_OUT/results/<dataset>_describe.json."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attack import Target  # noqa: E402
from world import DATASETS, GROUPS, OUT, World  # noqa: E402

for ds in DATASETS:
    w = World(ds)
    owned = w.owner >= 0
    per_user = lambda mask: np.array([(mask & (w.owner == u)).sum() for u in w.users])
    trained, late = per_user(owned & w.trained), per_user(owned & ~w.trained)
    trust, distrust = per_user(owned & w.trained & (w.trust == 1)), per_user(owned & w.trained & (w.trust == 0))
    degree = np.bincount(np.r_[w.src, w.dst], minlength=w.n)[w.users]
    stranger = [Target(w, int(u), 0, False) for u in w.users]
    half = [Target(w, int(u), 0, True) for u in w.users]
    search, search_half = ([Target(w, int(u), 0, known, wanted=0) for u in w.users] for known in (False, True))  # distrust partners
    group_share = np.array([(~w.without(w.members(s, g))).mean() for s in range(96) for g in range(GROUPS)])
    out = {
        "nodes": int(np.unique(np.r_[w.src, w.dst]).size), "node_slots": int(w.n), "edges": len(w.src), "distrust_share": float((w.trust == 0).mean()),
        "clients": len(w.clients), "snapshots": {int(c): int(n) for c, n in w.n_shots.items()}, "edges_per_client": {int(c): int((w.client == c).sum()) for c in w.clients},
        "trained_edges": int(w.trained.sum()), "audited_users": len(w.users), "degree": [int(degree.min()), float(np.median(degree)), int(degree.max())],
        "users_degree_4_to_20": int(((degree >= 4) & (degree <= 20)).sum()),
        "audited_edges_trained": int((owned & w.trained).sum()), "audited_edges_never": int((owned & ~w.trained).sum()), "edges_between_audited": int((w.touches & ~owned).sum()),
        "audited_trust_trained": int(trust.sum()), "audited_distrust_trained": int(distrust.sum()), "touching_share": float(w.touches.mean()),
        "users_trained": int((trained > 0).sum()), "users_never": int((late > 0).sum()), "users_both": int(((trained > 0) & (late > 0)).sum()),
        "users_trust": int((trust > 0).sum()), "users_distrust": int((distrust > 0).sum()), "users_trust_and_distrust": int(((trust > 0) & (distrust > 0)).sum()),
        "stranger_users": sum(t.usable for t in stranger), "stranger_partners": int(sum(len(t.positives) for t in stranger if t.usable)),
        "acquaintance_users": sum(t.usable for t in half), "acquaintance_partners": int(sum(len(t.positives) for t in half if t.usable)),
        **{f"search_{name}_{what}": n for name, targets in (("stranger", search), ("acquaintance", search_half))
           for what, n in (("users", sum(t.usable for t in targets)), ("partners", int(sum(len(t.positives) for t in targets if t.usable))))},
        "search_stranger_given": int(sum(t.given.sum() for t in search if t.usable)),  # partners whom the user distrusted; the others only distrusted the user
        "edges_leaving_with_group": {"mean": float(group_share.mean()), "smallest": float(group_share.min()), "largest": float(group_share.max())}, "edges_never_in_a_loss": int((~w.trained).sum()), "class_weight_ratio": float((w.trained & (w.trust == 1)).sum() / (w.trained & (w.trust == 0)).sum()),
    }
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    (OUT / "results" / f"{ds}_describe.json").write_text(json.dumps(out, indent=1))
    print(ds, json.dumps(out))
