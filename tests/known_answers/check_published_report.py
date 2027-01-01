"""analysis/published_report.py on made-up scores: levels and differences must come back. BBD_OUT=<empty folder> python tests/known_answers/check_published_report.py"""

import os
import sys
from pathlib import Path

import numpy as np

if not os.environ.get("BBD_OUT"):
    raise SystemExit("set BBD_OUT")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from blindbydesign.analysis import published_report as cr  # noqa: E402

rng, G = np.random.default_rng(0), cr.GROUPS
folder = cr.CASES / "made_up"
folder.mkdir(parents=True)
for s in range(12):
    group = rng.permutation(np.arange(200) % G)
    holds = group[:, None] != np.arange(G + 1)
    edge = rng.normal(0, 1, (200, 1)) + 0.05 * holds + rng.normal(0, 0.1, G + 1) + rng.normal(0, 0.05, (200, G + 1))
    stat = 0.6 + 0.02 * (np.arange(G)[:, None] != np.arange(G + 1)) + rng.normal(0, 0.005, (G, G + 1))
    np.savez(folder / f"s{s:03d}.npz", group=group, edge_score=edge, stat_attack=stat, utility=np.full(G + 1, 0.8))
r = cr.evaluation("made_up")
a = r["attack"]
print(
    "published score: original %.3f, holders %.3f, retrains %.3f (0.620, 0.620, 0.600); difference %.3f, p %.4f"
    % (
        a["original"]["estimate"],
        a["holders"]["estimate"],
        a["retrain"]["estimate"],
        a["holders_minus_retrain"]["estimate"],
        a["holders_minus_retrain"]["p"],
    )
)
print(
    "single edges: difference %.3f (0.050), share %.3f, expected %.3f"
    % (
        r["edge_score"]["difference"]["estimate"],
        r["edge_score"]["higher_under_holders"]["estimate"],
        np.mean(rng.normal(0.05, 0.05 * 2**0.5, 100000) > 0),
    )
)

folder = cr.CASES / "whole_made_up"
folder.mkdir(parents=True)
(cr.CASES / "whole_gnndelete_made_up").symlink_to(
    folder
)  # the same files under a name whose scores rise with better forgetting
for s in range(24):
    level = 0.6 + rng.normal(0, 0.05)  # splits differ much more than the two models of a split
    pair = level + np.array([[0.0, 0.02]]) + rng.normal(0, 0.004, (1, 2))
    np.savez(
        folder / f"s{s:03d}.npz",
        stat_attack=pair,
        utility=np.array([0.8, 0.81]),
        original_on_original_graph=np.array(pair[0, 1] + 0.05),
        edge_score=np.zeros((9, 2)),
    )
w = cr.whole("whole_made_up")
got = {
    "range": (w["attack"]["range"]["estimate"], 0.02),
    "effect of the graph": (w["effect_of_the_graph"]["estimate"], 0.05),
    "utility": (w["utility"]["original_minus_retrain"]["estimate"], 0.01),
    "range of a rising score": (cr.whole("whole_gnndelete_made_up")["attack"]["range"]["estimate"], -0.02),
}
print(
    "whole request:",
    ", ".join(f"{k} {v:.4f} ({want})" for k, (v, want) in got.items()),
    "interval of the range",
    [round(x, 4) for x in w["attack"]["range"]["ci"]],
)
if any(abs(v - want) > 0.003 for v, want in got.values()) or not w["attack"]["range"]["ci"][0] > 0.015:
    raise SystemExit("WRONG")
