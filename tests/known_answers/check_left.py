"""kept, removed and left, and the readings of the observer and the insider, on made-up models with a known answer.

python tests/known_answers/check_left.py [<empty folder>]          without the argument, $BBD_OUT names the folder

Every made-up model fits an edge by a common score, noise and, if it holds the edge's user, a trace of 0.3 logits. The six methods are replaced by
rules: finetune changes nothing, flip is an exact retrain, influence removes half of the trace, gnndelete wipes the traces of all users, push doubles
the trace of the users who stay and leaves nothing of the deleted ones, ascent lowers the deleted users to -0.3. Expected as multiples of the trace: see EXPECTED.
Every model also shifts all its logits by one number, the same for both labels, because the observer's logits are not centred.
For exact retraining itself, models that lack two groups hold a trace of 1.4 times 0.3 logits, so 0.75 (1.4 - 1) = 0.3 of the trace is left (40 splits).
"""

import os
import sys
from pathlib import Path

if len(sys.argv) > 1:
    os.environ["BBD_OUT"] = sys.argv[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np  # noqa: E402

from blindbydesign.analysis import additions as more  # noqa: E402
from blindbydesign.analysis import planned as a  # noqa: E402
from blindbydesign.attacks.observer import RatingReader  # noqa: E402
from blindbydesign.core.world import BASE, GROUPS, World  # noqa: E402
from blindbydesign.paths import OUT  # noqa: E402

EXPECTED = {
    "finetune": (1, 0, 1),
    "flip": (1, 1, 0),
    "influence": (1, 0.5, 0.5),
    "gnndelete": (0, 0, 0),
    "push": (2, 2, 0),
    "ascent": (1, 2, -1),
}  # kept, removed, left
RULE = {
    "finetune": (1, 1),
    "flip": (1, 0),
    "influence": (1, 0.5),
    "gnndelete": (0, 0),
    "push": (2, 0),
    "ascent": (1, -1),
}  # trace of users who stay, of deleted users
w, rng, splits, baseline = World("bitcoinalpha"), np.random.default_rng(0), 24, 40
size, sign = len(w.src), np.where(w.trust == 1, 1, -1)
common, touched, group_of = rng.normal(1, 1, size), w.owner >= 0, np.zeros(size, int)
rows = RatingReader(w).rows


def model(split: int, missing: int, request: int | None, rule: tuple[float, float]) -> np.ndarray:
    """Logits of a model trained without group `missing` (-1: with all), after `request`."""
    group = np.where(
        touched, w.groups(split)[np.searchsorted(w.users, np.maximum(w.owner, 0)).clip(max=len(w.users) - 1)], -2
    )
    factor = np.where(group == request, rule[1], rule[0]) if request is not None else np.ones(size)
    held = touched & w.trained & (group != missing)
    x = sign * common + rng.normal(0, 0.2, size) + rng.normal(0, 0.5, 2)[0] + 0.3 * sign * held * factor
    if request is not None and rule[1] < 0:  # the push below 0 also meets users whom the base never held
        x = np.where((group == request) & w.trained & ~held, sign * common - 0.3 * sign, x)
    return np.stack([x, x])


def save(folder: str, name: str, **arrays) -> None:
    path = OUT / folder / "bitcoinalpha" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


for s in range(splits):
    plain = [model(s, g, None, (1, 1)) for g in range(GROUPS)] + [model(s, -1, None, (1, 1))]
    for g, x in zip([*range(GROUPS), BASE], plain):
        save("models", f"N/s{s:03d}_g{g}.npz", logits=x.astype(np.float32))
    read = {"N": plain[:GROUPS], "unlearned": [plain[-1]], "other": []}
    for m in a.METHODS:
        for g in range(GROUPS):
            ours, other = model(s, -1, g, RULE[m]), model(s, g, (g + 1) % GROUPS, RULE[m])
            save("unlearned", f"{m}/s{s:03d}_g{g}.npz", logits=ours.astype(np.float32))
            save("unlearned_other", f"{m}/s{s:03d}_g{g}.npz", logits=other.astype(np.float32))
            read["unlearned"].append(ours), read["other"].append(other)
    for name, xs in read.items():
        save(
            "rating",
            f"{name}/s{s:03d}.npz",
            rows=rows,
            groups=w.groups(s),
            logits=np.stack([x[0, rows] for x in xs]).astype(np.float32),
        )

found, bad = a.unlearn(w, splits)["methods"], 0
for m, want in EXPECTED.items():
    e = found[m]["trained_all"]
    unit, got = e["trace"]["estimate"], [e["kept"]["estimate"], e["removal"]["estimate"], e["left"]["estimate"]]
    ok = all(abs(x / unit - y) < 0.2 + 0.25 * abs(y) for x, y in zip(got, want))
    bad += not ok
    print(
        f"{m:10s} kept, removed, left in units of the trace: {', '.join(f'{x / unit:5.2f}' for x in got)}; expected {want}; old difference {(unit - got[1]) / unit:5.2f}",
        "" if ok else "WRONG",
    )
for name, left in (("insider", a.insider_left(w, splits)), ("observer", a.observer_left(w))):
    print(
        name, {k: f"{v['estimate']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]" for k, v in left.items() if k != "holm"}
    )
    for m, want in EXPECTED.items():
        x = left[m]
        if (
            name == "insider"
        ):  # the observer's AUC compares trust with distrust edges, on which the traces have opposite signs
            bad += not (
                (x["ci"][0] < 0.5 < x["ci"][1]) or abs(x["estimate"] - 0.5) < 0.02
                if want[2] == 0
                else (x["estimate"] - 0.5) * want[2] > 0.02
            )
        else:
            bad += not (abs(x["estimate"] - 0.5) < 0.02 if want[2] == 0 else (x["estimate"] - 0.5) * want[2] > 0.02)

# exact retraining as one more method, with a second missing group that makes the trace larger
rng = np.random.default_rng(1)
for s in range(baseline):
    group, two = (
        np.where(touched, w.groups(s)[np.searchsorted(w.users, np.maximum(w.owner, 0)).clip(max=len(w.users) - 1)], -2),
        [],
    )
    if s >= splits:
        one = [model(s, g, None, (1, 1)) for g in range(GROUPS)]
        save(
            "rating",
            f"N/s{s:03d}.npz",
            rows=rows,
            groups=w.groups(s),
            logits=np.stack([x[0, rows] for x in one]).astype(np.float32),
        )
        for g, x in enumerate(one):
            save("models", f"N/s{s:03d}_g{g}.npz", logits=x.astype(np.float32))
    for g in range(GROUPS):
        held = touched & w.trained & (group != g) & (group != (g + 1) % GROUPS)
        x = sign * common + rng.normal(0, 0.2, size) + rng.normal(0, 0.5, 2)[0] + 1.4 * 0.3 * sign * held
        two.append(np.stack([x, x]))
        save("models", f"two/s{s:03d}_g{g}.npz", logits=two[-1].astype(np.float32))
    save(
        "rating",
        f"two/s{s:03d}.npz",
        rows=rows,
        groups=w.groups(s),
        logits=np.stack([x[0, rows] for x in two]).astype(np.float32),
    )
exact = more.exact_values(w, baseline)
unit, b, literal = (float(np.mean(list(exact["all"][k].values()))) for k in ("T1", "b", "literal"))
print(
    f"exact retraining, {len(exact['all']['b'])} splits: b {b / unit:.3f} and Eqs. 8 to 10 {literal / unit:.3f} in units of the trace; expected 0.300"
)
bad += abs(b / unit - 0.3) > 0.08 or abs(literal / unit - 0.3) > 0.12 or len(exact["all"]["b"]) != baseline
for m, want in EXPECTED.items():
    d = more.against_exact(more.left_values(w, m)["all"], exact["all"]["b"])
    ok = (
        abs(d["D"] / unit - (want[2] - 0.3)) < 0.2 + 0.25 * abs(want[2])
        and d["ci"][0] < d["D"] < d["ci"][1]
        and abs(d["D"] - (d["value"] - d["exact"])) < 1e-12
    )
    bad += not ok
    print(
        f"{m:10s} left minus exact retraining in units of the trace: {d['D'] / unit:5.2f}, expected {want[2] - .3:5.2f}",
        "" if ok else "WRONG",
    )
# the size of the test of D when value and baseline have the same mean and share their splits
draws, reject = np.random.default_rng(2), 0
for _ in range(2000):
    base = draws.normal(0, 1, 96)
    value = 0.5 * base[:24] + draws.normal(0, 1, 24)
    reject += more.against_exact(dict(enumerate(value)), dict(enumerate(base)))["p"] < 0.05
print(f"test of D under equal means: rejections at 5%: {reject / 2000:.4f}")
bad += abs(reject / 2000 - 0.05) > 0.02
raise SystemExit(int(bad))
