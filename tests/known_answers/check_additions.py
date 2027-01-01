"""analysis/additions.py on made-up models with known answers.

BBD_OUT=<empty folder> python tests/known_answers/check_additions.py
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
if not os.environ.get("BBD_OUT"):
    raise SystemExit("set BBD_OUT, or the check would write among the real results")
from blindbydesign.analysis import additions as more  # noqa: E402
from blindbydesign.analysis import planned as a  # noqa: E402
from blindbydesign.attacks.observer import RatingReader  # noqa: E402
from blindbydesign.attacks.partner_search import Target  # noqa: E402
from blindbydesign.core.world import BASE, GROUPS, NEW, World  # noqa: E402
from blindbydesign.paths import OUT  # noqa: E402
from blindbydesign.runs.tasks import chosen  # noqa: E402

G, S = "bitcoinalpha", 24
w, second, rng, bad = World(G), World(G + NEW), np.random.default_rng(0), 0
a.SPLITS.update(N=S, H=S), more.SPLITS.update(N=S, H=S)
rows = RatingReader(w).rows


def expect(name: str, found: float, wanted: float, within: float) -> None:
    global bad
    ok = abs(found - wanted) <= within
    bad += not ok
    print("ok  " if ok else "FAIL", f"{name}: {found:.4f}, expected {wanted:.4f} +- {within}")


def save(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def group_of(world: World, split: int) -> np.ndarray:
    owner = np.maximum(world.owner, 0)
    return np.where(
        world.owner >= 0, world.groups(split)[np.searchsorted(world.users, owner).clip(max=len(world.users) - 1)], -2
    )


def logits(world: World, gain: np.ndarray, noise: float = 0.02, observed: bool = False) -> np.ndarray:
    """Margins 1 + common part + the gain of every edge; a shift per model and label. In models that the observer reads, the shift is the same for both labels, because its logits are not centred."""
    shift = rng.normal(0, 0.3, 2)
    sign = np.where(world.trust == 1, 1, -1)
    x = (
        sign * (1 + common[world.dataset] + gain)
        + (shift[0] if observed else shift[world.trust])
        + noise * rng.normal(size=len(sign))
    )
    return np.stack([x, x]).astype(np.float32)


common = {x.dataset: rng.normal(0, 0.5, len(x.src)) for x in (w, second)}
distrusted = np.unique(w.owner[(w.owner >= 0) & w.trained & (w.trust == 0)])
marked = distrusted[::10]  # these users alone leave a trace, on distrust edges
strong = np.isin(w.owner, marked) & (w.trust == 0) & w.trained
half_lost = {}
for s in range(S):
    group, held = group_of(w, s), w.withheld(s, 0.25)
    plain = [logits(w, 2.0 * strong * (group != g), observed=True) for g in range(GROUPS)]
    base = logits(w, 2.0 * strong)
    for g in range(GROUPS):
        save(OUT / "models" / G / "N" / f"s{s:03d}_g{g}.npz", logits=plain[g])
        # withheld run: trace 0.5 in the loss, 0.2 out of it, on distrust edges
        gain = (group != g) * (w.owner >= 0) * w.trained * (w.trust == 0) * np.where(held, 0.2, 0.5)
        save(OUT / "models" / G / "H" / f"s{s:03d}_g{g}.npz", logits=logits(w, gain))
        # ascent: requests 0 and 1 release the original model, the others remove everything
        steps = 0 if g < 2 else 3
        save(
            OUT / "unlearned" / G / "ascent" / f"s{s:03d}_g{g}.npz",
            logits=logits(w, 2.0 * strong * ((group != g) | (steps == 0))),
            epochs=steps,
        )
        save(
            OUT / "unlearned_other" / G / "ascent" / f"s{s:03d}_g{g}.npz",
            logits=logits(w, 2.0 * strong * (group != g) * ((group != (g + 1) % GROUPS) | ((g + 1) % GROUPS < 2))),
            epochs=steps,
        )
        # requests of one user: the user of the request loses the trace, the others of the group keep it
        for kind, asked in (("unlearned", g), ("unlearned_other", (g + 1) % GROUPS)):
            out_of_base = (group == g) if kind == "unlearned_other" else np.zeros(len(group), bool)
            user = np.isin(w.owner, chosen(G, s, asked, 5))
            every = 1.0 * (w.owner >= 0) * w.trained
            save(
                OUT / kind / G / "gnndelete_plan_5" / f"s{s:03d}_g{g}.npz",
                logits=logits(w, every * ~out_of_base * np.where(user, 0.25, 1.0)),
                masks=np.ones((3, w.n), bool),
            )
    save(OUT / "models" / G / "N" / f"s{s:03d}_g{BASE}.npz", logits=base)
    save(
        OUT / "rating" / G / "N" / f"s{s:03d}.npz",
        rows=rows,
        groups=w.groups(s),
        logits=np.stack([x[0, rows] for x in plain]),
    )
    # `upside`: a method that stores the deleted distrust ratings with the opposite sign
    pairs = {}
    for name, sign in (("ascent_slow", -1.0), ("ascent_weak", 0.0)):
        ours = [
            logits(w, 1.5 * (w.trust == 0) * w.trained * np.where(group == g, sign, 0.0), 0.4, True)[0, rows]
            for g in range(GROUPS)
        ]
        other = [logits(w, 0.0 * strong, 0.4, True)[0, rows] for g in range(GROUPS)]
        save(
            OUT / "rating" / G / "tuned" / name / f"s{s:03d}.npz",
            rows=rows,
            groups=w.groups(s),
            logits=np.stack(ours + other),
        )
    own = w.groups(s)
    saw = own[:, None] != np.arange(GROUPS)
    pair = 0.5 + 0.1 * (saw[:, :, None].astype(float) - saw[:, None, :])
    for folder in (OUT / "search" / G / "N", OUT / "attack" / G / "N"):
        save(
            folder / f"s{s:03d}.npz",
            users=w.users,
            groups=own,
            none_logit=np.concatenate([0.4 + 0.05 * saw[:, None], pair], 1),
            half_logit=np.concatenate([0.4 + 0.05 * saw[:, None], 0 * pair + 0.5], 1),
            none_placebo_logit=np.concatenate([0.4 + 0.05 * saw[:, None], 0.5 + 0.5 * (pair - 0.5)], 1),
            half_placebo_logit=np.concatenate([0.4 + 0.05 * saw[:, None], 0 * pair + 0.5], 1),
        )
    # by direction: the attack finds only partners whom the user distrusted; every third user has none of these, every fifth only these
    given, received = np.concatenate([0 * pair[:, :1] + 0.4, pair], 1), np.full((len(own), GROUPS + 1, GROUPS), 0.5)
    given[::3], received[::5] = np.nan, np.nan
    save(
        OUT / "search_direction" / G / f"s{s:03d}.npz",
        users=w.users,
        groups=own,
        all=np.concatenate([0 * pair[:, :1] + 0.4, pair], 1),
        given=given,
        received=received,
    )
    save(
        OUT / "search_current" / G / f"s{s:03d}.npz",
        users=w.users,
        groups=own,
        stranger_pairs=pair,
        acquaintance_pairs=0 * pair + 0.5,
    )
    save(
        OUT / "search_control" / G / f"s{s:03d}.npz",
        users=w.users,
        groups=own,
        stranger_pairs=0 * pair + 0.52,
        acquaintance_pairs=0 * pair + 0.5,
    )
    trust, one = w.trust, np.where(w.trust == 1, 1.0, -1.0)
    wrong = rng.random(len(trust)) < 0.2
    save(
        OUT / "central_average" / G / f"s{s:03d}.npz", one=np.where(wrong, -one, one), last10=one, last25=one, four=one
    )
    save(
        OUT / "central" / G / f"s{s:03d}.npz",
        one=np.where(wrong, -one, one),
        seen_four=np.ones(len(trust), bool),
        trained=w.trained,
        trust=trust,
    )
quality = {"flip_plan": 0.30, "flip_slow": 0.10, "flip_fast": 0.02, "flip_short": 0.20, "flip_long": 0.40}
for s in more.SELECTION:
    save(OUT / "models" / G / "N" / f"s{s:03d}_g{BASE}.npz", logits=logits(w, 0.0 * strong))
    for name, share in quality.items():
        for g in range(GROUPS):
            x = np.where(w.trust == 1, 1.0, -1.0) * np.where(rng.random(len(w.trust)) < share, -1, 1)
            save(OUT / "unlearned" / G / name / f"s{s:03d}_g{g}.npz", logits=np.stack([x, x]))

# two methods for the paired comparisons, on models that remember all trained edges: `keeps` changes nothing, `exact` removes the whole trace
toy, usual = ("keeps", "exact"), []
for s in range(S):
    group, own = group_of(w, s), w.groups(s)
    for g in range(GROUPS):
        here = lambda *gone: 1.0 * (w.owner >= 0) * w.trained * ~np.isin(group, gone)
        asked = (g + 1) % GROUPS
        for name, first, second in (("keeps", here(), here(g)), ("exact", here(g), here(g, asked))):
            save(OUT / "unlearned" / G / name / f"s{s:03d}_g{g}.npz", logits=logits(w, first))
            save(OUT / "unlearned_other" / G / name / f"s{s:03d}_g{g}.npz", logits=logits(w, second))
    luck = rng.normal(0, 0.05)  # shared by both methods, so only the paired difference is sharp
    auc = np.array([0.5] * GROUPS + [0.55, 0.60 + luck + rng.normal(0, 0.002), 0.62 + luck + rng.normal(0, 0.002)])
    usual.append(auc)
    at = [w.users[own == g] for g in range(GROUPS)]
    save(
        OUT / "link_selected" / G / f"s{s:03d}.npz",
        models=np.array([*"01234", "original", *toy]),
        **{f"users_{g}": u for g, u in enumerate(at)},
        **{f"logit_{g}": np.tile(auc, (len(u), 1)) for g, u in enumerate(at)},
    )
    saw = own[:, None] != np.arange(GROUPS)
    score = np.concatenate([np.full((len(own), 1), 0.6), np.full((len(own), GROUPS), 0.6), 0.5 + 0.1 * saw], 1)
    save(
        OUT / "search_leak_selected" / G / f"s{s:03d}_0of1.npz",
        users=w.users,
        groups=own,
        methods=np.array(toy),
        none_logit=score,
        half_logit=0 * score + 0.5,
    )
(OUT / "results").mkdir(exist_ok=True)
(OUT / "results" / f"{G}_selected.json").write_text(json.dumps({"folders": {"finetune": "keeps", "flip": "exact"}}))

# longer training: after 100 rounds the same models as after 50, after 150 a second effect of 1.0 on all distrust edges
for s in range(a.SPLITS["L"]):
    group = group_of(w, s)
    for g in range(GROUPS):
        plain = np.load(OUT / "models" / G / "N" / f"s{s:03d}_g{g}.npz")["logits"]
        save(OUT / "models" / G / "L" / f"s{s:03d}_g{g}_r100.npz", logits=plain)
        save(
            OUT / "models" / G / "L" / f"s{s:03d}_g{g}.npz",
            logits=plain - 1.0 * (w.trust == 0) * w.trained * (w.owner >= 0) * (group != g),
        )

margin = 1 + common[G]
softplus = lambda x: np.logaddexp(0, -x)
gain_of = lambda size: softplus(margin) - softplus(
    margin + size
)  # what `size` more margin takes off the loss of an edge
mean_gain = lambda size, users: np.mean(
    [gain_of(size)[(w.owner == u) & w.trained & (w.trust == 0)].mean() for u in users]
)

r = more.per_user(w, 20_000)["first_distrust"]
scale = mean_gain(2.0, marked)
expect("users with a significant trace", r["significant_positive"], len(marked), 0)
expect("top users", r["top_users"], len(marked), 0)
expect("share of the top tenth (class centring passes a little of it on to the 36 others)", r["top_share"], 1.0, 0.1)
expect("mean trace", r["mean"], scale * len(marked) / len(distrusted), 0.02)
expect("median trace", r["median"], 0.0, 0.05)
expect("correlation of the halves is that of noise and a few users", r["halves"], 0.3, 0.35)

r = more.common(w)["distrust"]
expect("in the loss, users with both kinds", r["in_loss_both"]["estimate"], mean_gain(0.5, distrusted), 0.03)
expect("withheld, users with both kinds", r["withheld_both"]["estimate"], mean_gain(0.2, distrusted), 0.03)
expect(
    "withheld, users without distrust edges in the loss",
    r["withheld_only"]["estimate"],
    mean_gain(0.2, distrusted),
    0.04,
)
inside, outside = (
    np.stack([w.trained & (w.trust == 0) & (w.withheld(s, 0.25) == x) for s in range(S)]) for x in (False, True)
)
count = sum(
    len(np.intersect1d(w.owner[i & (w.owner >= 0)], w.owner[o & (w.owner >= 0)])) for i, o in zip(inside, outside)
)
expect("number of user-split pairs with both kinds", r["in_loss_both"]["pairs"], count, 0)

r = more.stops(w)
expect("untouched requests", r["untouched"]["requests"], 2 * S, 0)
expect(
    "left after untouched requests",
    r["untouched"]["distrust"]["left"]["estimate"],
    scale * len(marked) / len(distrusted),
    0.06,
)
expect("left after the other requests", r["changed"]["distrust"]["left"]["estimate"], 0.0, 0.04)

r = more.exposed(w)["first"]
expect("insider on the distrust edges of the marked users", r["insider_distrust"]["top"]["estimate"], 1.0, 0.05)
expect("insider on the distrust edges of the others", r["insider_distrust"]["others"]["estimate"], 0.5, 0.04)
expect("search for trust partners in made-up files", r["stranger_attack"]["top"]["estimate"], 0.6, 1e-6)
expect("a placebo with half of the effect, marked users", r["placebo_search"]["top"]["estimate"], 0.55, 1e-6)
expect("stranger minus placebo, marked users", r["stranger_minus_placebo_search"]["top"]["estimate"], 0.05, 1e-6)

r = (
    more.reverse(w)
    if (OUT / "rating" / G / "unlearned").exists()
    else {n: more.observer_with_reference(w, n) for n in ("ascent_slow", "ascent_weak")}
)
expect("ratings stored upside down: success", float(r["ascent_slow"]["success"]["estimate"] < 0.3), 1, 0)
expect("ratings stored upside down: chosen lambda is negative", float(r["ascent_slow"]["lambda"] < 0), 1, 0)
expect(
    "ratings stored upside down: gain over the control",
    float(r["ascent_slow"]["gain_difference"]["ci"][0] > 0.02),
    1,
    0,
)
expect("nothing stored: gain over the control", r["ascent_weak"]["gain_difference"]["estimate"], 0.0, 0.02)

r = more.search(w)
expect("search, stranger", r["N"]["none_logit"]["estimate"], 0.6, 1e-6)
expect("search, acquaintance", r["N"]["half_logit"]["estimate"], 0.5, 1e-6)
expect("search, a placebo with half of the effect", r["N"]["none_placebo_logit"]["estimate"], 0.55, 1e-6)
expect("search, stranger minus placebo", r["N"]["none_minus_placebo"]["estimate"], 0.05, 1e-6)
expect("search, stranger minus placebo, significant", float(r["N"]["none_minus_placebo"]["p"] < 0.001), 1, 0)
expect("search, acquaintance minus placebo", r["N"]["half_minus_placebo"]["estimate"], 0.0, 1e-6)
expect("search, current graph minus control", r["current"]["stranger"]["difference"]["estimate"], 0.08, 1e-6)
d, n = r["direction"]["first"], len(w.users)
for kind, wanted, users in (
    ("all", 0.6, n),
    ("given", 0.6, n - len(range(0, n, 3))),
    ("received", 0.5, n - len(range(0, n, 5))),
    ("given_minus_received", 0.1, sum(i % 3 > 0 and i % 5 > 0 for i in range(n))),
):
    expect(f"search by direction, {kind}", d[kind]["estimate"], wanted, 1e-6)
    expect(f"search by direction, {kind}, users", d[kind]["users"], users, 0)
wrong, seen, edges = 0, [0, 0], set(zip(w.src.tolist(), w.dst.tolist(), w.trust.tolist()))
for u in map(int, w.users):  # the direction of real edges, looked up one by one
    target = Target(w, u, 0, False, wanted=0)
    for v, given in zip(target.positives.tolist(), target.given.tolist()) if target.usable else ():
        seen[given] += 1
        wrong += (
            given != ((u, v, 0) in edges)
            or not (given or (v, u, 0) in edges)
            or (u, v, 1) in edges
            or (v, u, 1) in edges
        )
expect("partners with the wrong direction", wrong, 0, 0)
expect("partners whom a user distrusted", seen[1], 89, 0)
expect("partners who only distrusted a user", seen[0], 31, 0)
r = more.selection(w)["methods"]["flip"]
expect("best setting", float(r["best"] == "flip_fast"), 1, 0)
expect("all settings seen", float(r["complete"]), 1, 0)

everyone = lambda size: np.mean(
    [gain_of(size)[(w.owner == u) & w.trained].mean() for u in np.unique(w.owner[w.trained & (w.owner >= 0)])]
)
r = more.small(w)["gnndelete_plan_5"]
expect("small requests, kept", r["all"]["kept"]["estimate"], everyone(1.0), 0.03)
expect("small requests, left", r["all"]["left"]["estimate"], everyone(0.25), 0.03)
r = more.average(w)
expect("one client, last weights", float(0.3 < r["held_out"]["one"]["estimate"] < 0.7), 1, 0)
expect("one client, averaged weights", r["held_out"]["last10"]["estimate"], 1.0, 1e-9)
expect("one client, both kinds of edges", r["held_out"]["edges"] + r["trained"]["edges"], len(w.trust), 0)
expect(
    "one client, last weights minus four clients, edges in the loss",
    r["trained"]["one"]["minus_four"]["estimate"],
    r["trained"]["one"]["estimate"] - 1,
    1e-12,
)

r = more.compare(w)
usual = np.array(usual)[:, -2:]
expect("usual link attack, order of the two methods", float(r["usual"]["order"] == ["finetune", "flip"]), 1, 0)
expect(
    "usual link attack, paired difference",
    r["usual"]["first_minus_second"]["estimate"],
    float(np.diff(usual).mean() * -1),
    1e-12,
)
expect(
    "usual link attack, significant only when paired",
    float(r["usual"]["first_minus_second"]["p_t"] < 1e-6 and a.interval(usual[:, 0])["ci"][1] > usual[:, 1].mean()),
    1,
    0,
)
expect(
    "usual link attack, share of splits with the lower value",
    r["usual"]["lowest"]["finetune"],
    float((usual[:, 0] < usual[:, 1]).mean()),
    1e-12,
)
expect(
    "left, a method that keeps all minus one that removes all",
    r["left"]["distrust"]["pairs"]["finetune_minus_flip"]["estimate"],
    mean_gain(1.0, distrusted),
    0.03,
)
expect("left, the second one is closest to zero", float(r["left"]["distrust"]["closest_to_zero"][0] == "flip"), 1, 0)
expect("search, change under exact retraining", r["search"]["stranger"]["exact"]["estimate"], -0.1, 1e-6)
expect("search, change if nothing is removed", r["search"]["stranger"]["finetune"]["change"]["estimate"], 0.0, 1e-6)
expect(
    "search, distance to exact retraining if nothing is removed",
    r["search"]["stranger"]["finetune"]["minus_exact"]["estimate"],
    0.1,
    1e-6,
)
expect(
    "search, distance to exact retraining if all is removed",
    r["search"]["stranger"]["flip"]["minus_exact"]["estimate"],
    0.0,
    1e-6,
)
expect("search, an attack that never works", r["search"]["acquaintance"]["flip"]["change"]["estimate"], 0.0, 1e-6)
one = a.insider_left(w, S, toy)
expect(
    "insider before the request, on the same splits",
    r["insider"]["finetune"]["before"]["estimate"],
    one["original"]["estimate"],
    1e-12,
)
expect("insider if nothing is removed", r["insider"]["finetune"]["after"]["estimate"], 1.0, 0.01)
expect("insider if all is removed", r["insider"]["flip"]["after"]["estimate"], 0.5, 0.03)
expect(
    "insider, difference of the two estimates",
    r["insider"]["flip"]["difference"]["estimate"],
    one["exact"]["estimate"] - one["original"]["estimate"],
    1e-12,
)

r, main = more.exact(w, S), more.compare(w)["search"]
expect("exact retraining, search for trust partners", r["trust_stranger"]["estimate"], -0.1, 1e-6)
expect("exact retraining, an attack that never works", r["trust_acquaintance"]["estimate"], 0.0, 1e-6)
expect(
    "exact retraining, search for distrust partners as in the comparison",
    r["distrust_stranger"]["estimate"],
    main["stranger"]["exact"]["estimate"],
    1e-12,
)
expect("exact retraining, insider", r["insider"]["estimate"], 0.5 - a.trace(w)["membership"]["estimate"], 0.05)
expect("exact retraining, observer", r["observer"]["estimate"], 0.5 - a.ratings(w)["N"]["calibrated"]["estimate"], 0.05)

r = more.longer(w)
expect(
    "longer training, the same models",
    max(abs(r["rounds_100"][k]["estimate"]) for k in ("all", "trust", "distrust")),
    0.0,
    1e-12,
)
added = np.mean(
    [
        (softplus(margin + 2.0 * np.isin(u, marked)) - softplus(margin + 1.0 + 2.0 * np.isin(u, marked)))[
            (w.owner == u) & w.trained & (w.trust == 0)
        ].mean()
        for u in distrusted
    ]
)
expect("longer training, a second effect on distrust edges", r["rounds_150"]["distrust"]["estimate"], added, 0.03)
expect("longer training, trust edges unchanged", r["rounds_150"]["trust"]["estimate"], 0.0, 1e-12)
expect("longer training, splits", r["splits"], 16, 0)

# the rates at 1% false positives, against a plain loop
audit = a.arm(w, "N")
fit, own = audit.tables(w.trained, 0)["all"], audit.own
negative = [
    fit[s, u, m] - fit[s, u, q]
    for s in range(S)
    for u in range(fit.shape[1])
    for m in range(5)
    for q in range(5)
    if m != q and own[s, u] not in (m, q) and not np.isnan(fit[s, u, 0])
]
positive = [
    fit[s, u, m] - fit[s, u, own[s, u]]
    for s in range(S)
    for u in range(fit.shape[1])
    for m in range(5)
    if m != own[s, u] and not np.isnan(fit[s, u, 0])
]
expect(
    "insider at 1% false positives",
    more.low_rate(w)["insider"]["pooled"],
    float((np.array(positive) > np.quantile(negative, 0.99)).mean()),
    1e-12,
)
stored = {"holm": {"half_logit:flip_slow": 0.1, "flip_slow": 0.2}, "scores": [1]}
expect(
    "names of settings replaced, also in compound keys",
    float(
        more.renamed(stored, {"flip_slow": "flip"}) == {"holm": {"half_logit:flip": 0.1, "flip": 0.2}, "scores": [1]}
    ),
    1,
    0,
)
raise SystemExit(int(bad > 0))
