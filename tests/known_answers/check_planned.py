"""analysis/planned.py on made-up models whose traces are known: does every section return what was put in?

BBD_OUT=<empty folder> python tests/known_answers/check_planned.py <dataset>
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from blindbydesign.analysis import planned as analyze  # noqa: E402
from blindbydesign.core.world import BASE, GROUPS, World  # noqa: E402
from blindbydesign.paths import OUT  # noqa: E402

if not os.environ.get("BBD_OUT"):
    raise SystemExit("set BBD_OUT, or the check would write among the real results")
w, S = World(sys.argv[1]), 6
analyze.SPLITS = dict.fromkeys(analyze.SPLITS, S)
rng = np.random.default_rng(0)
difficulty = -0.6 - 0.3 * rng.random(
    len(w.src)
)  # fit of every edge without any trace; far enough below zero for all shifts
TRACE, SPILL, LATE, WITHHELD, REMOVED = 0.10, 0.02, 0.03, 0.04, 0.06
STEPS, active = (0, 1, 1, 2, 30), np.unique(np.r_[w.src, w.dst])
reached = np.zeros((3, w.n), bool)
reached[2, active[: len(active) // 4]] = True  # users whose state the last operator of GNNDelete replaces
FACTS = {"ascent": lambda g: {"epochs": STEPS[g]}, "gnndelete": lambda g: {"masks": reached}}


def store(folder: Path, name: str, fit: np.ndarray, **extra) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if (fit >= 0).any():
        raise ValueError("a made-up fit is not a log-likelihood")
    signed = -np.log(np.exp(-fit) - 1)  # inverse of fit = -softplus(-signed margin)
    np.savez(folder / name, logits=(signed * np.where(w.trust == 1, 1, -1)).astype(np.float64), **extra)


def fit_of(
    split: int, group: int, trace: float, late: float, noise: float, withheld: np.ndarray | None = None
) -> np.ndarray:
    saw = ~np.isin(w.owner, w.members(split, group))  # the model trained on this edge's audited user
    gain = np.where(w.trained, trace, late)
    if withheld is not None:
        gain = np.where(withheld, WITHHELD, gain)
    shift = rng.normal(0, 0.05, 2)[w.trust]  # a class-wide shift of the model, to be removed by centring
    out = difficulty + saw * gain + shift + noise * rng.normal(size=len(saw))
    return np.stack([out, out])


def fit_of_other(split: int, group: int, noise: float) -> np.ndarray:
    """After request group + 1, from a base that never saw `group`: no trace of `group`, TRACE - REMOVED of the deleted group, TRACE of the others."""
    mine, deleted = (np.isin(w.owner, w.members(split, g % GROUPS)) for g in (group, group + 1))
    gain = np.where(mine, 0.0, np.where(deleted, TRACE - REMOVED, TRACE)) * w.trained
    out = difficulty + gain + rng.normal(0, 0.05, 2)[w.trust] + noise * rng.normal(size=len(mine))
    return np.stack([out, out])


for s in range(S):
    held = w.withheld(s, 0.25)
    for g in range(GROUPS):
        name = f"s{s:03d}_g{g}.npz"
        store(OUT / "models" / w.dataset / "N", name, fit_of(s, g, TRACE, LATE, 0.002))
        store(OUT / "models" / w.dataset / "H", name, fit_of(s, g, TRACE, LATE, 0.002, held))
        store(OUT / "models" / w.dataset / "D3", name, fit_of(s, g, 3 * TRACE, LATE, 0.002))
        store(OUT / "models" / w.dataset / "L", f"s{s:03d}_g{g}_r100.npz", fit_of(s, g, 2 * TRACE, LATE, 0.002))
        for k, method in enumerate(
            analyze.METHODS
        ):  # the unlearned model loses REMOVED on the users of its own request
            store(
                OUT / "unlearned" / w.dataset / method,
                name,
                fit_of(s, g, REMOVED, 0.0, 0.002 * (k + 1)),
                **FACTS.get(method, lambda g: {})(g),
            )
            store(
                OUT / "unlearned_other" / w.dataset / method,
                name,
                fit_of_other(s, g, 0.002 * (k + 1)),
                **FACTS.get(method, lambda g: {})(g),
            )
    store(OUT / "models" / w.dataset / "N", f"s{s:03d}_g{BASE}.npz", fit_of(s, BASE, TRACE, LATE, 0.002))
    own = w.groups(s)
    saw = own[:, None] != np.arange(GROUPS)
    pair = 0.5 + 0.1 * (saw[:, :, None].astype(float) - saw[:, None, :])
    plain = 0.4 + 0.05 * saw
    for folder in ("N", "D3"):
        (OUT / "attack" / w.dataset / folder).mkdir(parents=True, exist_ok=True)
        np.savez(
            OUT / "attack" / w.dataset / folder / f"s{s:03d}.npz",
            users=w.users,
            groups=own,
            none_logit=np.concatenate([plain[:, None], pair], 1),
        )
    (OUT / "leak" / w.dataset).mkdir(parents=True, exist_ok=True)
    table = np.full((len(w.users), 1 + 5 * len(analyze.METHODS)), 0.55) + rng.normal(
        0, 0.001, (len(w.users), 1 + 5 * len(analyze.METHODS))
    )
    for k in range(len(analyze.METHODS)):
        table[np.arange(len(own)), 1 + 5 * k + own] += 0.07
    for part in range(2):
        half = np.full_like(table, np.nan)
        half[part::2] = table[part::2]
        np.savez(
            OUT / "leak" / w.dataset / f"s{s:03d}_{part}of2.npz",
            users=w.users,
            groups=own,
            methods=np.array(analyze.METHODS),
            none_logit=half,
        )

t, u, a, l = analyze.trace(w), analyze.unlearn(w, S), analyze.attacks(w), analyze.leaks(w, S)
got = {
    "trained trace": (t["trained"]["all"]["estimate"], TRACE),
    "distrust trace": (t["trained"]["distrust"]["estimate"], TRACE),
    "never-trained trace": (t["never"]["all"]["estimate"], LATE),
    "trained minus never": (t["trained_minus_never"]["estimate"], TRACE - LATE),
    "control, in loss": (t["control"]["all"]["in_loss"]["estimate"], TRACE),
    "control, withheld": (t["control"]["all"]["withheld"]["estimate"], WITHHELD),
    "control, difference": (t["control"]["all"]["difference"]["estimate"], TRACE - WITHHELD),
    "membership": (t["membership"]["estimate"], 1.0),
    "removal": (u["methods"]["flip"]["trained_all"]["removal"]["estimate"], REMOVED),
    "kept": (u["methods"]["flip"]["trained_all"]["kept"]["estimate"], TRACE),
    "left": (u["methods"]["flip"]["trained_all"]["left"]["estimate"], TRACE - REMOVED),
    "removal, never-trained": (u["methods"]["flip"]["never_all"]["removal"]["estimate"], 0.0),
    "attack": (a["N"]["none_logit"]["estimate"], 0.6),
    "attack alone, trained": (a["N"]["none_logit"]["plain_trained"], 0.45),
    "attack alone, own": (a["N"]["none_logit"]["plain_own"], 0.40),
    "leak, own minus others": (l["scores"]["none_logit"]["push"]["own_minus_others"]["estimate"], 0.07),
    "leak, own": (l["scores"]["none_logit"]["push"]["own"]["estimate"], 0.62),
    "leak, original": (l["scores"]["none_logit"]["original"]["estimate"], 0.55),
}
# shifts that a model applies to the logits of a class, not to their losses: no trace at all, and a trace on top
logit = rng.normal(1.0, 1.5, len(w.src)) * np.where(w.trust == 1, 1, -1)
own = np.stack([w.groups(s) for s in range(S)])
for effect in (0.0, 0.3):
    raw, shift = np.zeros((S, GROUPS, 1, len(w.src))), rng.normal(0, 0.5, (S, GROUPS, 2))
    for s in range(S):
        for m in range(GROUPS):
            raw[s, m, 0] = (
                logit
                + shift[s, m][w.trust]
                + effect * ~np.isin(w.owner, w.members(s, m)) * np.where(w.trust == 1, 1, -1)
            )
    same = analyze.Audit(w, own, analyze.aligned(w, raw, w.trained, 0)).tables(w.trained, 0)["all"]
    value = analyze.crossed(analyze.others_minus_own(same), own)["estimate"]
    level = (
        raw
        - np.take_along_axis(
            shift - shift.mean(1, keepdims=True), np.broadcast_to(w.trust, (S, GROUPS, len(w.trust))), 2
        )[:, :, None]
    )  # the same mean shift for all
    want = analyze.crossed(analyze.others_minus_own(analyze.Audit(w, own, level).tables(w.trained, 0)["all"]), own)[
        "estimate"
    ]
    got[f"aligned logits, effect {effect}"] = (value, want)

# the insider on released models: against a loop over single users, and a released model that equals the retrain must give one half
n, group = len(w.users), w.groups(0)
count = np.stack([rng.poisson(4, n), rng.poisson(1, n)], 1)
ours, gold = rng.normal(size=(n, 2, 1 + GROUPS)) + rng.normal(size=(1, 2, 1 + GROUPS)), rng.normal(size=(n, 2, GROUPS))
ours[:, :, 3] = gold[:, :, 2]
table, gap = analyze.fits_better(group, ours, gold, count), 0.0
for i in range(n):
    for j in range(1 + GROUPS):
        if count[i].sum() == 0:
            gap = max(gap, float(not np.isnan(table[i, j])))
            continue
        g, total = group[i], 0.0
        for c in (0, 1):
            users = [v for v in range(n) if group[v] != g and (j == 0 or group[v] != j - 1) and count[v, c]]
            total += (
                count[i, c]
                / count[i].sum()
                * (ours[i, c, j] - gold[i, c, g] - np.mean([ours[v, c, j] - gold[v, c, g] for v in users]))
            )
        gap = max(gap, abs(table[i, j] - (0.5 if j == 3 and g == 2 else float(total > 0))))
got["insider, against a loop"] = (gap, 0.0)
i = analyze.insiders(w, S)
got["insider, original"], got["insider, others' requests"] = (
    (i["original"]["estimate"], 1.0),
    (i["flip"]["others"]["estimate"], 1.0),
)

q = analyze.requests(w, S)
got["gradient ascent, steps"] = (
    float(q["ascent_steps"] == {"0": S, "1": 2 * S, "2": S, "30": S} and q["requests"] == 5 * S),
    1.0,
)
got["GNNDelete, users reached"] = (q["gnndelete_reach"]["mean"], (len(active) // 4) / len(active))

bad = 0
for name, (value, want) in got.items():
    wrong = abs(value - want) > max(0.004, 0.03 * abs(want))  # centring shrinks a trace by one or two percent
    bad += wrong
    print("%-26s got %.4f, put in %.4f%s" % (name, value, want, "   WRONG" if wrong else ""))
# the packed scores must give the same results as the model files
from blindbydesign.analysis import pack  # noqa: E402

pack.PART = 4  # so that the scores of the six splits need a second part

model_files, sections = (
    ("models", "unlearned", "unlearned_other"),
    {
        "trace": analyze.trace,
        "dose": analyze.dose,
        "unlearn": lambda x: analyze.unlearn(x, S),
        "insiders": lambda x: analyze.insiders(x, S),
        "requests": lambda x: analyze.requests(x, S),
        "utility": lambda x: analyze.utility(x, S),
    },
)
analyze.logits, plain = (
    (lambda *a, f=analyze.logits: f(*a).astype(np.float32)),
    analyze.logits,
)  # packed files hold single precision, as the real models do
before = {k: json.dumps(f(w)) for k, f in sections.items()}
pack.main(w.dataset)
for folder in model_files:
    (OUT / folder).rename(OUT / f"{folder}_away")
for k, f in sections.items():
    same = json.dumps(f(w)) == before[k]
    bad += not same
    print(f"section {k} from the packed scores: {'identical' if same else 'DIFFERENT'} ({len(before[k])} characters)")
for folder in model_files:
    (OUT / f"{folder}_away").rename(OUT / folder)
analyze.logits = plain
print(
    "p of the primary test %.4f; %d users; uncentred estimate %.4f"
    % (t["trained"]["all"]["p"], t["trained"]["all"]["users"], t["raw"]["all"]["estimate"])
)
raise SystemExit(int(bad > 0))
