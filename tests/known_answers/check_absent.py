"""Unlearning from a model that never saw a group must not read an edge of that group.

python tests/known_answers/check_absent.py <graph> <group> <method or setting> [...]          needs the stored models of split 0

1. Without absent users the result is the stored one, bit for bit. (Skipped if the unlearned models are not stored.)
2. With absent users, exchanging the labels and the partners of all their edges changes nothing, bit for bit.
3. The same exchange does change the result when the users are not declared absent, so test 2 can fail.
"""

import sys
from copy import copy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from blindbydesign.core.world import BASE, World  # noqa: E402
from blindbydesign.runs.tasks import backbone, feature_seed, load, model_path, unlearned_path, weights  # noqa: E402
from blindbydesign.unlearning.methods import METHODS, SETTINGS, request  # noqa: E402

torch.set_num_threads(1)
NAME, SPLIT, GROUP = sys.argv[1], 0, int(sys.argv[2])
SHORT: dict[str, dict] = {}
w, b, bad = World(NAME), backbone(NAME), 0
mine, asked = w.members(SPLIT, GROUP), w.members(SPLIT, (GROUP + 1) % 5)
changed, rng = copy(w), np.random.default_rng(1)
hit = ~w.without(mine)
changed.src, changed.dst, changed.trust = w.src.copy(), w.dst.copy(), w.trust.copy()
changed.trust[hit] = 1 - w.trust[hit]
for ends, others in ((changed.src, w.dst), (changed.dst, w.src)):  # move the end that is not one of the absent users
    move = hit & ~np.isin(ends, mine) & np.isin(others, mine)
    ends[move] = rng.permutation(ends[move])
assert np.array_equal(changed.without(mine), ~hit) and (changed.src != w.src).any() and (changed.dst != w.dst).any()


def run(world, base, users, seed, method, **more):
    name, options = SETTINGS.get(method, (method, {}))
    return METHODS[name](
        request(world, b, base, users, feature_seed(SPLIT), seed, **more), **{**options, **SHORT.get(name, {})}
    )


def same(x, y):
    return all(np.array_equal(np.asarray(x[k]), np.asarray(y[k])) for k in x)


for method in sys.argv[3:]:
    SHORT = {}
    first, stored = "not stored", unlearned_path(NAME, SPLIT, GROUP, method)
    if stored.exists():
        stored, ours = (
            load(stored),
            run(w, weights(model_path(NAME, "N", SPLIT, BASE)), mine, 10 * SPLIT + GROUP, method),
        )
        first = np.array_equal(ours["flat"].numpy().astype(np.float32), stored["flat"]) and all(
            np.array_equal(np.asarray(v), stored[k]) for k, v in ours.items() if k != "flat"
        )
    base, SHORT = (
        weights(model_path(NAME, "N", SPLIT, GROUP)),
        {"gnndelete": {"epochs": 20}},
    )  # GNNDelete is slow, and 20 epochs read the same data
    plain, other = (run(x, base, asked, 10 * SPLIT + (GROUP + 1) % 5, method, absent=mine) for x in (w, changed))
    open_, moved = (run(x, base, asked, 10 * SPLIT + (GROUP + 1) % 5, method) for x in (w, changed))
    steps = f"| ascent steps {plain['epochs']} and {open_['epochs']}" if method == "ascent" else ""
    results = first, same(plain, other), not same(open_, moved)
    bad += not all(results)
    print(
        method,
        "stored result repeated:",
        results[0],
        "| absent edges never read:",
        results[1],
        "| the test notices edges that are read:",
        results[2],
        steps,
        flush=True,
    )
raise SystemExit(int(bad > 0))
