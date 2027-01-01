"""Level and power of the crossed test on simulated tables, with and without class centring.

python tests/known_answers/check_level.py <seed> <simulations>
python tests/known_answers/check_level.py <seed> <simulations> null     # only the rejection rate without a trace, with and without shifts; fast enough for 100,000 data sets
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from blindbydesign.core.crossed_test import class_centred, combine, crossed, others_minus_own  # noqa: E402

rng, n_sim = np.random.default_rng(int(sys.argv[1])), int(sys.argv[2])
S, U, M = 24, 100, 5
hits, bad = {}, 0
if sys.argv[3:] == ["null"]:
    rate = np.zeros((2, 2))
    for _ in range(n_sim):
        own = np.stack([rng.permutation(np.arange(U) % M) for _ in range(S)])
        count = np.stack([rng.poisson(6, U) * (rng.random(U) < 0.95), rng.poisson(2, U) * (rng.random(U) < 0.6)], 1)
        count[count.sum(1) == 0, 0] = 1
        count = np.broadcast_to(count, (S, U, 2))
        noise = rng.normal(0, 0.3, (S, U, 2, M)) + rng.normal(0, 0.2, (S, 1, 2, M))
        x = class_centred(noise, count > 0)
        # a shift that depends on the group that a model left out must not change the centred tables at all
        missing = np.stack([[(count[s, own[s] == m, 1]).sum() for m in range(M)] for s in range(S)])
        moved = class_centred(noise + np.stack([0.01 * missing, -0.02 * missing], 1)[:, None], count > 0)
        bad = max(bad, float(np.nanmax(np.abs(moved - x))))
        for i, table in enumerate((combine(np.nan_to_num(x), count), x[:, :, 1])):
            rate[i] += crossed(others_minus_own(table), own, draws=999, seed=int(rng.integers(1 << 40)))[
                "p"
            ] <= np.array([0.05, 0.01])
    for name, (five, one) in zip(("all", "distrust"), rate / n_sim):
        print("%-9s rejects %.4f at 5%% and %.4f at 1%% in %d data sets without a trace" % (name, five, one, n_sim))
    print("largest change of a centred fit by shifts that depend on the left-out group: %.1e" % bad)
    raise SystemExit(int(bad > 1e-12 or rate[:, 0].max() / n_sim > 0.05 + 4 * np.sqrt(0.05 * 0.95 / n_sim)))
for sim in range(n_sim):
    own = np.stack([rng.permutation(np.arange(U) % M) for _ in range(S)])
    # users differ in their number of trust and distrust edges; some have one class only
    count = np.stack([rng.poisson(6, U) * (rng.random(U) < 0.95), rng.poisson(2, U) * (rng.random(U) < 0.6)], 1)
    count[count.sum(1) == 0, 0] = 1
    count = np.broadcast_to(count, (S, U, 2))
    noise = rng.normal(0, 0.3, (S, U, 2, M)) + rng.normal(
        0, 0.2, (S, 1, 2, M)
    )  # users differ, and models shift whole classes
    is_own = own[..., None] == np.arange(M)
    # a model that misses many distrust edges fits every distrust edge worse: a group effect without any user-specific memory
    missing = np.stack([[(count[s, own[s] == m, 1]).sum() for m in range(M)] for s in range(S)])
    drift = -0.02 * (missing - missing.mean(1, keepdims=True))
    for name, shift, trace in (
        ("null", 0, 0),
        ("class shift", drift, 0),
        ("trace 0.02", 0, 0.02),
        ("shift + trace 0.02", drift, 0.02),
    ):
        means = noise - trace * is_own[:, :, None]
        means = means + np.stack([-0.5 * np.broadcast_to(shift, (S, M)), np.broadcast_to(shift, (S, M))], 1)[:, None]
        for how in ("raw", "centred"):
            x = class_centred(means, count > 0) if how == "centred" else np.where(count[..., None] > 0, means, np.nan)
            for edges, table in (("all", combine(np.nan_to_num(x), count)), ("distrust", x[:, :, 1])):
                r = crossed(others_minus_own(table), own, draws=999, seed=sim)
                hits.setdefault((name, how, edges), []).append(
                    (r["p"] <= 0.05, r["estimate"], abs(r["estimate"]) > r["mde"] / 2.802 * 1.96)
                )
for key, v in hits.items():
    v = np.array(v, float)
    print("%-20s %-8s %-9s rejects %.3f, mean estimate %+.4f" % (*key, v[:, 0].mean(), v[:, 1].mean()), flush=True)
    bad += (
        key[1] == "centred"
        and key[0] in ("null", "class shift")
        and v[:, 0].mean() > 0.05 + 4 * np.sqrt(0.05 * 0.95 / n_sim)
    )
raise SystemExit(int(bad > 0))
