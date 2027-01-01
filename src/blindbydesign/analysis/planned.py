"""The planned estimates (docs/PLAN.md). scripts/analyze.py runs them.

Sections: trace dose attacks ratings unlearn insiders leaks requests link current current_control newusers utility central. Each one writes
<dataset>_<section>.json into the folder of the results. A section uses the splits whose files are complete and says how many.
"""

from __future__ import annotations

import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
from scipy.stats import t as student
from sklearn.metrics import matthews_corrcoef

from blindbydesign.attacks.current_graph import audited_rows
from blindbydesign.attacks.partner_search import auc_rows
from blindbydesign.core.crossed_test import (
    POWER,
    class_centred,
    combine,
    crossed,
    holm,
    others_minus_own,
    user_bootstrap,
)
from blindbydesign.core.world import BASE, GROUPS, NEW, PLANNED, RATED, SPLITS, WITH_ORIGINAL, World
from blindbydesign.paths import OUT, RESULTS
from blindbydesign.unlearning.methods import METHODS as REGISTERED

METHODS = tuple(REGISTERED)


# -- loading -----------------------------------------------------------------------------------------
def packed(folder: Path, groups: range | list[int], tail: str) -> Path | None:
    """The file of analysis/pack.py that replaces a folder of models, if there is one."""
    name = (
        ("other_" if folder.parent.parent.name == "unlearned_other" else "")
        + f"{folder.name}{tail}"
        + (f"_g{BASE}" if list(groups) == [BASE] else "")
    )
    path = OUT / "packed" / f"{folder.parent.name}_{name}.npz"
    return path if path.exists() else None


def stored(pack: Path, key: str) -> np.ndarray:
    """An array with one entry per split. A large packed file has parts (<name>.part2.npz and so on), so that no file is larger than 8 MB."""
    return np.concatenate([np.load(p)[key] for p in (pack, *sorted(pack.parent.glob(f"{pack.stem}.part*.npz")))])


def complete(folder: Path, splits: int, groups: range | list[int], tail: str = "") -> list[int]:
    pack = packed(folder, groups, tail)
    if pack is not None:
        return [int(s) for s in stored(pack, "splits") if s < splits]
    return [s for s in range(splits) if all((folder / f"s{s:03d}_g{g}{tail}.npz").exists() for g in groups)]


def logits(folder: Path, splits: list[int], groups: range | list[int], tail: str = "") -> np.ndarray:
    """(splits, models, views, edges); from a packed file, edges and views that the analysis does not read are NaN."""
    pack = packed(folder, groups, tail)
    if pack is not None:
        with np.load(pack) as z:
            at = [list(stored(pack, "splits")).index(s) for s in splits]
            out = np.full((len(splits), len(z["groups"]), 2, int(z["edges"])), np.nan, np.float32)
            out[:, :, z["view"], z["rows"]] = stored(pack, "logits")[at]
        return out

    def one(s: int, g: int) -> np.ndarray:
        with np.load(folder / f"s{s:03d}_g{g}{tail}.npz") as z:
            return z["logits"]

    return np.stack([np.stack([one(s, g) for g in groups]) for s in splits])


# -- from logits to user tables ----------------------------------------------------------------------
class Audit:
    """Fit of the audited edges, per user, class and model."""

    def __init__(self, w: World, own: np.ndarray, raw: np.ndarray, statistic: str = "loss") -> None:
        self.w, self.own = w, own
        signed = raw * np.where(w.trust == 1, 1, -1)
        self.fit = -np.logaddexp(0, -signed) if statistic == "loss" else signed  # (splits, models, views, edges)
        self.user = np.searchsorted(w.users, np.maximum(w.owner, 0)).clip(max=len(w.users) - 1)

    def means(self, mask: np.ndarray, view: int) -> tuple[np.ndarray, np.ndarray]:
        """Mean fit (splits, users, classes, models) and edge count (splits, users, classes) of the edges in `mask`."""
        w, size = self.w, 2 * len(self.w.users)
        n_splits, n_models = self.fit.shape[:2]
        mask = np.broadcast_to(mask, (n_splits, len(w.owner))) & (w.owner >= 0)
        count, total = np.zeros((n_splits, size)), np.zeros((n_splits, size, n_models))
        for s in range(n_splits):
            rows = np.flatnonzero(mask[s])
            cell = 2 * self.user[rows] + w.trust[rows]
            count[s] = np.bincount(cell, minlength=size)
            for m in range(n_models):
                total[s, :, m] = np.bincount(cell, self.fit[s, m, view, rows], size)
        mean = np.divide(total, count[..., None], out=np.zeros_like(total), where=count[..., None] > 0)
        return mean.reshape(n_splits, -1, 2, n_models), count.reshape(n_splits, -1, 2)

    def tables(
        self, mask: np.ndarray, view: int, centre: str = "class", reference: np.ndarray | None = None
    ) -> dict[str, np.ndarray]:
        """Fit per user and model for all, trust and distrust edges, (splits, users, models), NaN without edges.

        `reference` is the edge set whose class means are subtracted, by default the edges themselves.
        """
        means, count = self.means(mask, view)
        if centre == "class":
            if reference is None:
                means = np.nan_to_num(class_centred(means, count > 0))
            else:
                ref_means, ref_count = self.means(reference, view)
                average = ref_means - np.nan_to_num(class_centred(ref_means, ref_count > 0))
                present = ref_count > 0
                average = (
                    np.where(present[..., None], average, 0).sum(1, keepdims=True)
                    / np.maximum(present.sum(1), 1)[:, None, :, None]
                )
                means = np.where(count[..., None] > 0, means - average, 0)
        elif centre == "degree":  # within class and tercile of the user's number of edges
            degree = count.sum(2).mean(0)
            for third in np.array_split(np.argsort(degree, kind="stable"), 3):
                means[:, third] = np.nan_to_num(class_centred(means[:, third], count[:, third] > 0))
        one = lambda c: np.where(count[:, :, c, None] > 0, means[:, :, c], np.nan)
        return {"all": combine(means, count), "trust": one(1), "distrust": one(0)}


def aligned(w: World, raw: np.ndarray, mask: np.ndarray, view: int) -> np.ndarray:
    """The logits after every model was shifted, per class, to the mean over the models of its split; users have equal weight."""
    out = raw.copy()
    for c in (0, 1):
        rows = np.flatnonzero(mask & (w.owner >= 0) & (w.trust == c))
        if len(rows):
            ids, code, count = np.unique(w.owner[rows], return_inverse=True, return_counts=True)
            mean = (raw[:, :, view, rows].astype(float) / count[code]).sum(-1) / len(ids)
            out[:, :, view, rows] -= (mean - mean.mean(1, keepdims=True))[..., None]
    return out


def brief(r: dict) -> dict:
    """A crossed test without its values per split, which a t interval sums up: the splits are independent draws."""
    out = {k: v for k, v in r.items() if k != "per_split"}
    return {**out, "over_splits": interval(np.array(r["per_split"]), r["centre"])} if len(r["per_split"]) > 1 else out


def tidy(x: object) -> object:
    """Apply `brief` to every crossed test in a nested result."""
    if isinstance(x, dict):
        return brief(x) if "per_split" in x else {k: tidy(v) for k, v in x.items()}
    return x


def split_level(r: dict) -> dict:
    """The result of a crossed statistic with a t interval and p-value over the splits, for models that are not exchangeable."""
    x = np.array(r["per_split"])
    t = interval(x, r["centre"])
    return {
        "estimate": t["estimate"],
        "ci": t["ci"],
        "p": t["p_t"],
        "mde": float(POWER * x.std(ddof=1) / np.sqrt(len(x))),
        "splits": len(x),
        "permutation": brief(r),
    }


def test(audit: Audit, table: np.ndarray, **kw) -> dict:
    return crossed(others_minus_own(table), audit.own, **kw)


def higher_share(table: np.ndarray) -> np.ndarray:
    """L[s, u, m]: share of the other models that fit the user's edges better than model m; ties count one half."""
    a, b = table[..., None], table[..., None, :]
    share = ((a > b) + 0.5 * (a == b)).sum(2) - 0.5
    return np.where(np.isnan(table), np.nan, share / (table.shape[-1] - 1))


# -- sections ----------------------------------------------------------------------------------------
def owner_table(w: World, splits: list[int]) -> np.ndarray:
    return np.stack([w.groups(s) for s in splits])


def arm(w: World, name: str, statistic: str = "loss", splits: int | None = None, tail: str = "") -> Audit | None:
    folder = OUT / "models" / w.dataset / name
    ready = complete(folder, splits or SPLITS[name], range(GROUPS), tail)
    if not ready:
        return None
    return Audit(w, owner_table(w, ready), logits(folder, ready, range(GROUPS), tail), statistic)


def base_loss(audit: Audit, mask: np.ndarray, view: int) -> dict[str, float]:
    """Uncentred loss of a user's own model (it never saw the user), mean over users and splits; the scale of a trace."""
    tables = audit.tables(mask, view, centre="none")
    out = {}
    for name, table in tables.items():
        own = np.take_along_axis(table, audit.own[..., None], 2)[..., 0]
        out[name] = float(-np.nanmean(own))
    return out


def trace_of(audit: Audit, view: int, mask: np.ndarray, centre: str = "class") -> dict:
    return {k: test(audit, v) for k, v in audit.tables(mask, view, centre).items()}


def trace(w: World) -> dict:
    """The trace on trained and on later edges, by label, with all its variants (Tables 4 and 6)."""
    natural = arm(w, "N")
    fit = natural.tables(w.trained, 0)
    late = natural.tables(~w.trained, 1)
    out = {
        "splits": len(natural.own),
        "trained": {k: test(natural, v) for k, v in fit.items()},
        "never": {k: test(natural, v) for k, v in late.items()},
        "base_loss": base_loss(natural, w.trained, 0),
        "base_loss_never": base_loss(natural, ~w.trained, 1),
    }
    out["primary_bootstrap"] = user_bootstrap(others_minus_own(fit["all"]), natural.own)
    out["bootstrap"] = {k: user_bootstrap(others_minus_own(v), natural.own) for k, v in fit.items()}
    out["trained_minus_never"] = crossed(others_minus_own(fit["all"]) - others_minus_own(late["all"]), natural.own)
    out["membership"] = crossed(higher_share(fit["all"]), natural.own, centre=0.5)
    contrast = {k: others_minus_own(fit[k]) for k in ("trust", "distrust")}
    out["distrust_minus_trust"] = crossed(contrast["distrust"] - contrast["trust"], natural.own)
    out["distrust_minus_trust"]["bootstrap"] = user_bootstrap(contrast["distrust"] - contrast["trust"], natural.own)
    out["counts"] = {
        name: {"users": len(np.unique(w.owner[r])), "edges": len(r)}
        for name, r in (
            (f"{edges}_{k}", np.flatnonzero((w.owner >= 0) & m & np.isin(w.trust, c)))
            for edges, m in (("trained", w.trained), ("never", ~w.trained))
            for k, c in (("all", (0, 1)), ("trust", (1,)), ("distrust", (0,)))
        )
    }
    raw = natural.tables(w.trained, 0, centre="none")
    out["membership_raw"] = crossed(higher_share(raw["all"]), natural.own, centre=0.5)
    out["raw"] = {k: test(natural, v) for k, v in raw.items()}
    out["raw_never"] = trace_of(natural, 1, ~w.trained, "none")
    out["degree_centred"] = trace_of(natural, 0, w.trained, "degree")
    folder = OUT / "models" / w.dataset / "N"
    plain = logits(folder, complete(folder, SPLITS["N"], range(GROUPS)), range(GROUPS))
    margin = Audit(w, natural.own, plain, "margin")
    even = [Audit(w, natural.own, aligned(w, plain, mask, view)) for mask, view in ((w.trained, 0), (~w.trained, 1))]
    out["aligned"], out["aligned_never"] = trace_of(even[0], 0, w.trained), trace_of(even[1], 1, ~w.trained)
    out["margin"], out["margin_never"] = trace_of(margin, 0, w.trained), trace_of(margin, 1, ~w.trained)
    out["margin_raw"], out["margin_raw_never"] = (
        trace_of(margin, 0, w.trained, "none"),
        trace_of(margin, 1, ~w.trained, "none"),
    )

    held = arm(w, "H")
    if held is not None:
        ready = complete(OUT / "models" / w.dataset / "H", SPLITS["H"], range(GROUPS))
        withheld = np.stack([w.withheld(s, 0.25) for s in ready])
        a, b = (held.tables(m, 0, reference=w.trained) for m in (w.trained & ~withheld, withheld))
        out["control"] = {"splits": len(ready)}
        for k in ("all", "trust", "distrust"):
            out["control"][k] = {
                "in_loss": test(held, a[k]),
                "withheld": test(held, b[k]),
                "difference": crossed(others_minus_own(a[k]) - others_minus_own(b[k]), held.own),
            }
    for name, tail in (("U", ""), ("L", "_r100"), ("L", "")):
        other = OUT / "models" / w.dataset / name
        if complete(other, SPLITS[name], range(GROUPS), tail):
            audit = arm(w, name, tail=tail)
            out[f"arm_{name}{tail}"] = {
                "splits": len(audit.own),
                "trained": trace_of(audit, 0, w.trained),
                "never": trace_of(audit, 1, ~w.trained),
                "base_loss": base_loss(audit, w.trained, 0),
            }
    return out


def dose(w: World) -> dict:
    """The trace and the insider when the audited edges count 3, 10 or 30 times in the loss (Figure 2)."""
    out = {}
    for name in ("N", "D3", "D10", "D30"):
        audit = arm(w, name, splits=SPLITS["D3"])  # every dose on the same splits, also weight 1
        if audit is None:
            continue
        fit = audit.tables(w.trained, 0)
        out[name] = {
            "splits": len(audit.own),
            "trace": {k: test(audit, v) for k, v in fit.items()},
            "base_loss": base_loss(audit, w.trained, 0),
            "membership": crossed(higher_share(fit["all"]), audit.own, centre=0.5),
        }
    return out


def attack_table(pair: np.ndarray) -> np.ndarray:
    """D[s, u, m]: mean AUC of the other models' scores minus the score of reference model m."""
    m = pair.shape[-1]
    return (pair[:, :, 1:].sum(2) - 0.5) / (m - 1)


def attacks(w: World) -> dict:
    """The stranger and the acquaintance who search for trust partners, at every dose (Table 4, Figure 2)."""
    out = {}
    for name, splits in (("N", PLANNED), *((d, SPLITS[d]) for d in ("D3", "D10", "D30"))):
        folder = OUT / "attack" / w.dataset / name
        ready = [s for s in range(splits) if (folder / f"s{s:03d}.npz").exists()]
        if not ready:
            continue
        files = [dict(np.load(folder / f"s{s:03d}.npz")) for s in ready]
        own, result = owner_table(w, ready), {"splits": len(ready)}
        if not all((f["groups"] == g).all() for f, g in zip(files, own)):
            raise ValueError("the attack files belong to other splits")
        for key in (k for k in files[0] if k not in ("users", "groups")):
            pair = np.stack([f[key] for f in files]).astype(float)
            plain = pair[:, :, 0]  # released model alone, without calibration
            seen = own[..., None] != np.arange(GROUPS)
            result[key] = {
                **crossed(attack_table(pair), own, centre=0.5),
                "plain_trained": float(np.nanmean(np.where(seen, plain, np.nan))),
                "plain_own": float(np.nanmean(np.where(seen, np.nan, plain))),
            }
        out[name] = result
    return out


def centred_logits(raw: np.ndarray, user: np.ndarray, trust: np.ndarray) -> np.ndarray:
    """Subtract from every model its mean logit per class, every user with the same weight. `raw` is (..., models, edges).

    The planned observer read these logits. They need the label of every attacked edge, which the observer does not know (docs/PLAN.md, point 28).
    """
    out = raw.astype(float)
    for c in (0, 1):
        rows = np.flatnonzero(trust == c)
        ids, code, count = np.unique(user[rows], return_inverse=True, return_counts=True)
        out[..., rows] -= (out[..., rows] / count[code]).sum(-1, keepdims=True) / len(ids)
    return out


def rating_files(w: World, name: str, splits: int) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Ready splits, the rated edges and their logits (splits, models, edges) with all ratings of the user hidden."""
    folder = OUT / "rating" / w.dataset / name
    ready = [s for s in range(splits) if (folder / f"s{s:03d}.npz").exists()]
    data = [np.load(folder / f"s{s:03d}.npz") for s in ready]
    if not all((d["groups"] == w.groups(s)).all() for d, s in zip(data, ready)):
        raise ValueError("the rating files belong to other splits")
    return (
        (ready, data[0]["rows"], np.stack([d["logits"] for d in data]))
        if data
        else (ready, np.zeros(0, int), np.zeros(0))
    )


def rating_auc(w: World, rows: np.ndarray, score: np.ndarray) -> np.ndarray:
    """(users, ...): AUC with which a lower score marks the distrust ratings among the user's edges; `score` is (..., edges)."""
    out = np.full((len(w.users), *score.shape[:-1]), np.nan)
    for i, u in enumerate(w.users):
        at = np.flatnonzero(w.owner[rows] == u)
        if len(at):
            out[i] = auc_rows(-score[..., at].reshape(-1, len(at)), 1 - w.trust[rows[at]]).reshape(score.shape[:-1])
    return out


def against_retrain(w: World, rows: np.ndarray, group: np.ndarray, ours: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """(users, 1 + methods x groups): AUC of every released model minus the retrain without the user's group, in one split.

    `group` is the group of the user of every edge. The logits are used as they are, because the observer knows no label.
    """
    out = np.full((len(w.users), len(ours)), np.nan)
    for g in range(GROUPS):
        mine = group == g
        for j in range(len(ours)):
            auc = rating_auc(w, rows[mine], ours[j][mine].astype(float) - gold[g][mine])
            out[:, j] = np.where(np.isnan(auc), out[:, j], auc)
    return out


def ratings(w: World) -> dict:
    """The observer: does the released model tell which of a user's ratings were distrust? `calibrated_centred` is the version of the plan (see `centred_logits`)."""
    out = {}
    for name, splits in ((d, SPLITS[d]) for d in ("N", "D3", "D10", "D30")):
        ready, rows, raw = rating_files(w, name, splits)
        if not ready:
            continue
        own, result = (
            owner_table(w, ready),
            {"splits": len(ready), "edges": len(rows), "distrust": int((w.trust[rows] == 0).sum())},
        )
        for kind, x in (
            ("calibrated", raw.astype(float)),
            ("calibrated_centred", centred_logits(raw, w.owner[rows], w.trust[rows])),
        ):
            pairs = np.stack([rating_auc(w, rows, m[:, None] - m[None]) for m in x])  # splits, users, model, reference
            result[kind] = crossed((pairs.sum(2) - 0.5) / (GROUPS - 1), own, centre=0.5)
        plain = np.stack([rating_auc(w, rows, m) for m in raw.astype(float)])
        mine = np.take_along_axis(plain, own[..., None], 2)[..., 0]
        result.update(
            plain_own=interval(np.nanmean(mine, 1)),
            plain_trained=interval(np.nanmean((plain.sum(2) - mine) / (GROUPS - 1), 1)),
            plain_difference=crossed(others_minus_own(plain), own),
        )
        out[name] = result

    ready, rows, raw = rating_files(w, "unlearned", RATED)
    if ready and (found := observer_contrast(w, ready, rows, raw, METHODS)):
        out["unlearned"] = found
    return {**out, "left": observer_left(w)}


def observer_contrast(w: World, ready: list[int], rows: np.ndarray, raw: np.ndarray, methods: tuple[str, ...]) -> dict:
    """The observer with the exact retrain as the reference: success on the model that unlearned the user minus success on the others.

    `raw` is (splits, 1 + methods x groups, edges): the original model, then every method after each request.
    """
    ready_n, _, gold = rating_files(w, "N", RATED)
    if not set(ready) <= set(ready_n):
        return {}
    own, user = owner_table(w, ready), w.owner[rows]
    gold = gold[[ready_n.index(s) for s in ready]]
    table = np.stack(
        [against_retrain(w, rows, own[i][np.searchsorted(w.users, user)], raw[i], gold[i]) for i in range(len(ready))]
    )
    result = {"splits": len(ready), "original": interval(np.nanmean(table[:, :, 0], 1))}
    for k, method in enumerate(methods):
        five = table[:, :, 1 + k * GROUPS : 1 + (k + 1) * GROUPS]
        mine = np.take_along_axis(five, own[..., None], 2)[..., 0]
        result[method] = {
            "own_minus_others": split_level(crossed(-others_minus_own(five), own)),
            "own": interval(np.nanmean(mine, 1)),
            "others": interval(np.nanmean((five.sum(2) - mine) / (GROUPS - 1), 1)),
        }
    return {**result, "holm": holm({m: result[m]["own_minus_others"]["p"] for m in methods})}


def observer_left(w: World) -> dict:
    """The observer with a reference that never saw the user (as `insider_left`)."""
    out, asked, same = {}, [(g + 1) % GROUPS for g in range(GROUPS)], list(range(GROUPS))
    ready_n, rows, gold = rating_files(w, "N", WITH_ORIGINAL)
    first, _, released = rating_files(w, "unlearned", RATED)
    more, _, alone = rating_files(w, "original", WITH_ORIGINAL)
    original = {**{s: released[i][0] for i, s in enumerate(first)}, **{s: alone[i][0] for i, s in enumerate(more)}}
    ready = [s for s in sorted(original) if s in ready_n]
    if len(ready) > 1:
        wins = [pair_auc_raw(w, rows, np.repeat(original[s][None], GROUPS, 0), gold[ready_n.index(s)]) for s in ready]
        out["original"] = {"splits": len(ready), **crossed_success(np.stack(wins), owner_table(w, ready), same)}
    done, _, other = rating_files(w, "other", RATED)
    ready = [s for s in first if s in done]
    for k, method in enumerate(METHODS if len(ready) > 1 else ()):
        five = slice(k * GROUPS, (k + 1) * GROUPS)
        wins = [pair_auc_raw(w, rows, released[first.index(s)][1:][five], other[done.index(s)][five]) for s in ready]
        out[method] = {"splits": len(ready), **crossed_success(np.stack(wins), owner_table(w, ready), asked)}
    return {**out, "holm": holm({m: out[m]["p_t"] for m in METHODS if m in out})}


def next_group(w: World, splits: list[int], pairs: np.ndarray) -> dict:
    """The usual link attack with a reference: on the current graph, on that of the next group, and the difference (as in `current_control`)."""
    files = [OUT / "link_control" / w.dataset / f"s{s:03d}.npz" for s in splits]
    both = [i for i, f in enumerate(files) if f.exists()]
    if len(both) < 2:
        return {}
    own = owner_table(w, [splits[i] for i in both])
    a, b = (
        control_success(pairs[both], own, 0),
        control_success(np.stack([np.load(files[i])["pairs"] for i in both]), own, 1),
    )
    return {
        "splits": len(both),
        "current": interval(a, 0.5),
        "control": interval(b, 0.5),
        "difference": interval(a - b, 0.0),
    }


def link_table(w: World, d: dict, key: str, width: int) -> np.ndarray:
    """Users x models, put together from the five groups of one file of the usual link attack; the models are the retrains, the original and the methods."""
    x = np.full((len(w.users), *([width] * (d[f"{key}_0"].ndim - 1))), np.nan)
    for g in range(GROUPS):
        at = tuple(slice(0, n) for n in d[f"{key}_{g}"].shape[1:])
        x[(np.searchsorted(w.users, d[f"users_{g}"]), *at)] = d[f"{key}_{g}"]
    return x


def link(w: World, splits: int = PLANNED, source: str = "link", methods: tuple[str, ...] = METHODS) -> dict:
    """The usual link attack: the released model's own trust score on the graph after the request of the user's group."""
    folder, out, table = OUT / source / w.dataset, {}, partial(link_table, w)
    ready = [s for s in range(splits) if (folder / f"s{s:03d}.npz").exists()]
    if not ready:
        return out
    data, own = [dict(np.load(folder / f"s{s:03d}.npz")) for s in ready], owner_table(w, ready)
    width = max(len(d["models"]) for d in data)
    if any(len(d["models"]) > GROUPS + 1 and tuple(d["models"][GROUPS + 1 :].tolist()) != tuple(methods) for d in data):
        raise ValueError("the files hold other methods")
    for key in ("logit", "probability"):
        plain = np.stack([table(d, key, width) for d in data])
        five, mine = plain[..., :GROUPS], np.take_along_axis(plain, own[..., None], 2)[..., 0]
        out[key] = {
            "retrain": interval(np.nanmean(mine, 1)),
            "trained": interval(np.nanmean((five.sum(2) - mine) / (GROUPS - 1), 1)),
            "original": interval(np.nanmean(plain[..., GROUPS], 1)),
            "trained_minus_retrain": brief(crossed(others_minus_own(five), own)),
            "original_minus_retrain": interval(np.nanmean(plain[..., GROUPS] - mine, 1)),
        }
        full = [i for i, d in enumerate(data) if len(d["models"]) == width]
        out[key]["with_methods"] = {
            "splits": len(full),
            "retrain": interval(np.nanmean(mine[full], 1)),
            "original": interval(np.nanmean(plain[full][..., GROUPS], 1)),
        }
        for k, method in enumerate(methods if width > GROUPS + 1 else ()):
            x = plain[full, :, GROUPS + 1 + k]
            out[key][method] = {
                "after": interval(np.nanmean(x, 1)),
                "minus_retrain": interval(np.nanmean(x - mine[full], 1)),
            }
    pairs = np.stack([table(d, "pairs", width)[:, :GROUPS, :GROUPS] for d in data])
    out["dose"] = {}
    for arm in ("D3", "D10", "D30"):
        done = [s for s in range(SPLITS[arm]) if (folder / arm / f"s{s:03d}.npz").exists()]
        if done:
            files, theirs = [dict(np.load(folder / arm / f"s{s:03d}.npz")) for s in done], owner_table(w, done)
            five = np.stack([table(d, "logit", GROUPS) for d in files])
            out["dose"][arm] = {
                "splits": len(done),
                "trained_minus_retrain": crossed(others_minus_own(five), theirs),
                "calibrated": crossed(
                    (np.stack([table(d, "pairs", GROUPS) for d in files]).sum(2) - 0.5) / (GROUPS - 1),
                    theirs,
                    centre=0.5,
                ),
            }
    change = np.stack([d[f"query_change_{g}"] for d in data for g in range(GROUPS)])
    out.update(
        splits=len(ready),
        calibrated=brief(crossed((pairs.sum(2) - 0.5) / (GROUPS - 1), own, centre=0.5)),
        degree=float(np.nanmean(np.stack([table(d, "degree", width) for d in data]))),
        **({"next_group": next_group(w, ready, pairs)} if source == "link" else {}),
        largest_change_between_users=float(change[:, 0].max()),
        median_spread=float(np.median(change[:, 1])),
    )
    return out


def join_parts(files: list[Path]) -> dict[str, np.ndarray]:
    """One split of the runs on the exact current graph. Every user is in one part, the other parts hold NaN."""
    parts = [dict(np.load(f)) for f in files]
    out = {k: parts[0][k] for k in ("users", "groups", "methods")}
    if any(not np.array_equal(p[k], out[k]) for p in parts for k in out):
        raise ValueError("the parts belong to different splits")
    for k in (k for k in parts[0] if k not in out):
        x = np.stack([p[k] for p in parts])
        out[k] = np.where(np.isnan(x).all(0), np.nan, np.nansum(x, 0))
    return out


def current(w: World) -> dict:
    """All four adversaries on the exact current graph: the five retrains (48 splits), the original and the unlearned models (24 splits)."""
    files: dict[int, list[Path]] = {}
    for f in sorted((OUT / "current" / w.dataset).glob("s*_*of*.npz")):
        files.setdefault(int(f.name[1:4]), []).append(f)
    ready = [s for s, fs in files.items() if len(fs) == int(fs[0].stem.split("of")[1])]
    if not ready:
        return {}
    rows, own = audited_rows(w), owner_table(w, ready)
    user, trust = w.owner[rows], w.trust[rows]

    data = {s: join_parts(files[s]) for s in ready}
    if any((data[s]["groups"] != w.groups(s)).any() for s in ready):
        raise ValueError("the files belong to other splits")
    out, rated = {"splits": len(ready)}, np.isfinite(data[ready[0]]["observer"][0])
    for name in ("stranger", "acquaintance"):
        pairs = np.stack([data[s][f"{name}_pairs"] for s in ready])
        out[name] = crossed((pairs.sum(2) - 0.5) / (GROUPS - 1), own, centre=0.5)
    raw = np.stack([data[s]["observer"][:GROUPS][:, rated] for s in ready])
    for kind, x in (
        ("observer", raw.astype(float)),
        ("observer_centred", centred_logits(raw, user[rated], trust[rated])),
    ):
        pairs = np.stack([rating_auc(w, rows[rated], m[:, None] - m[None]) for m in x])
        out[kind] = crossed((pairs.sum(2) - 0.5) / (GROUPS - 1), own, centre=0.5)
    full = np.full((len(ready), GROUPS, 1, len(w.src)), np.nan)
    full[:, :, 0, rows] = np.stack([data[s]["insider"][:GROUPS] for s in ready])
    fit = Audit(w, own, full).tables(w.trained, 0)
    out["insider"], out["trace"] = (
        crossed(higher_share(fit["all"]), own, centre=0.5),
        {k: test(Audit(w, own, full), v) for k, v in fit.items()},
    )
    out["insider_raw"] = crossed(
        higher_share(Audit(w, own, full).tables(w.trained, 0, centre="none")["all"]), own, centre=0.5
    )

    with_methods = [s for s in ready if data[s]["stranger_released"].shape[1]]
    if len(with_methods) < 2:
        return out
    own, p = owner_table(w, with_methods), {}
    tables = {
        name: np.stack([data[s][f"{name}_released"] for s in with_methods]) for name in ("stranger", "acquaintance")
    }
    tables["observer"] = np.stack(
        [
            against_retrain(
                w,
                rows[rated],
                own[i][np.searchsorted(w.users, user[rated])],
                data[s]["observer"][GROUPS:][:, rated],
                data[s]["observer"][:GROUPS][:, rated],
            )
            for i, s in enumerate(with_methods)
        ]
    )
    out["unlearned"] = {"splits": len(with_methods)}
    for name, table in tables.items():
        result = {"original": interval(np.nanmean(table[:, :, 0], 1))}
        for k, method in enumerate(METHODS):
            five = table[:, :, 1 + k * GROUPS : 1 + (k + 1) * GROUPS]
            mine = np.take_along_axis(five, own[..., None], 2)[..., 0]
            result[method] = {
                "own_minus_others": split_level(crossed(-others_minus_own(five), own)),
                "own": interval(np.nanmean(mine, 1)),
                "others": interval(np.nanmean((five.sum(2) - mine) / (GROUPS - 1), 1)),
            }
            p.setdefault("observer" if name == "observer" else "partners", {})[f"{name}:{method}"] = result[method][
                "own_minus_others"
            ]["p"]
        out["unlearned"][name] = result
    out["unlearned"]["holm"] = {k: v for family in p.values() for k, v in holm(family).items()}
    return out


def control_success(pairs: np.ndarray, own: np.ndarray, shift: int) -> np.ndarray:
    """(splits,): mean success with the retrain of group own + shift as the reference, over released models that hold both groups' users or, without shift, the user."""
    values = []
    for x, group in zip(pairs, own):
        at, reference = np.arange(len(group)), (group + shift) % GROUPS
        free = (np.arange(GROUPS) != group[:, None]) & (np.arange(GROUPS) != reference[:, None])
        score = np.where(free, x[at, :, reference], 0).sum(1) / free.sum(1)
        values.append(np.nanmean(score))
    return np.array(values)


def current_control(w: World) -> dict:
    """The current-graph readings next to the same readings on the current graph of a group whose retrain did train on the user."""
    out, rows = {}, audited_rows(w)
    user, trust, tables = w.owner[rows], w.trust[rows], {}
    for name, shift in (("current", 0), ("current_control", 1)):
        files: dict[int, list[Path]] = {}
        for f in sorted((OUT / name / w.dataset).glob("s*_*of*.npz")):
            files.setdefault(int(f.name[1:4]), []).append(f)
        data = {s: join_parts(fs) for s, fs in files.items() if len(fs) == int(fs[0].stem.split("of")[1])}
        if len(data) < 2:
            return {}
        own, rated, at = owner_table(w, list(data)), np.isfinite(next(iter(data.values()))["observer"][0]), {}
        for k in ("stranger", "acquaintance"):
            at[k] = control_success(np.stack([d[f"{k}_pairs"] for d in data.values()]), own, shift)
        observer = np.stack([d["observer"][:GROUPS][:, rated] for d in data.values()])
        for k, x in (
            ("observer", observer.astype(float)),
            ("observer_centred", centred_logits(observer, user[rated], trust[rated])),
        ):
            at[k] = control_success(np.stack([rating_auc(w, rows[rated], m[:, None] - m[None]) for m in x]), own, shift)
        full = np.full((len(data), GROUPS, 1, len(w.src)), np.nan)
        full[:, :, 0, rows] = np.stack([d["insider"][:GROUPS] for d in data.values()])
        audit = Audit(w, own, full)
        fit = audit.tables(w.trained, 0)
        at["insider"] = control_success(
            (
                (fit["all"][..., None] > fit["all"][..., None, :])
                + 0.5 * (fit["all"][..., None] == fit["all"][..., None, :])
            )
            + np.where(np.isnan(fit["all"]), np.nan, 0)[..., None],
            own,
            shift,
        )
        for k, t in fit.items():
            at[f"trace_{k}"] = control_success(t[..., None] - t[..., None, :], own, shift)
        tables[name] = dict(zip(data, np.stack([at[k] for k in at], 1)))
        names = list(at)
    both = [s for s in tables["current"] if s in tables["current_control"]]
    a, b = (np.stack([tables[n][s] for s in both]) for n in ("current", "current_control"))
    for i, k in enumerate(names):
        centre = 0.0 if k.startswith("trace") else 0.5
        out[k] = {
            "current": interval(a[:, i], centre),
            "control": interval(b[:, i], centre),
            "difference": interval(a[:, i] - b[:, i], 0.0),
        }
    return {"splits": len(both), "readings": out}


def newusers(w: World, splits: int = 120) -> dict:
    """The trace and two adversaries for audited users that no earlier run has read (arm N, splits 96 to 119)."""
    new = World(w.dataset + NEW)
    audit = arm(new, "N", splits=splits)
    if audit is None:
        return {}
    fit, late = audit.tables(new.trained, 0), audit.tables(~new.trained, 1)
    out = {
        "splits": len(audit.own),
        "users": len(new.users),
        "edges": int(((new.owner >= 0) & new.trained).sum()),
        "with_edges": len(np.unique(new.owner[(new.owner >= 0) & new.trained])),
        "trained": {k: test(audit, v) for k, v in fit.items()},
        "never": {k: test(audit, v) for k, v in late.items()},
        "base_loss": base_loss(audit, new.trained, 0),
        "trained_minus_never": crossed(others_minus_own(fit["all"]) - others_minus_own(late["all"]), audit.own),
        "membership": crossed(higher_share(fit["all"]), audit.own, centre=0.5),
        "bootstrap": {k: user_bootstrap(others_minus_own(v), audit.own) for k, v in fit.items()},
        "counts": {
            k: {"users": len(np.unique(new.owner[r])), "edges": len(r)}
            for k, c in (("trust", 1), ("distrust", 0))
            for r in [np.flatnonzero((new.owner >= 0) & new.trained & (new.trust == c))]
        },
    }
    contrast = others_minus_own(fit["distrust"]) - others_minus_own(fit["trust"])
    out["distrust_minus_trust"] = {**crossed(contrast, audit.own), "bootstrap": user_bootstrap(contrast, audit.own)}
    ready, rows, raw = rating_files(new, "N", splits)
    if ready:
        for kind, x in (
            ("observer", raw.astype(float)),
            ("observer_centred", centred_logits(raw, new.owner[rows], new.trust[rows])),
        ):
            pairs = np.stack([rating_auc(new, rows, m[:, None] - m[None]) for m in x])
            out[kind] = crossed((pairs.sum(2) - 0.5) / (GROUPS - 1), owner_table(new, ready), centre=0.5)
    return out


def central(w: World) -> dict:
    """One client against four on the same edges, and on the edges that each of them scored in the earlier runs."""
    data = [dict(np.load(f)) for f in sorted((OUT / "central" / w.dataset).glob("s*.npz"))]
    if len(data) < 2:
        return {}
    seen_four, seen_one, trained, trust = (
        data[0][k].astype(bool) for k in ("seen_four", "seen_one", "trained", "trust")
    )
    out = {"splits": len(data)}
    for name, rows in (
        ("all", seen_four),
        ("trained", seen_four & trained),
        ("held_out", seen_four & ~trained),
        ("earlier_one", seen_one),
    ):
        entry = {"edges": int(rows.sum()), "distrust": int((~trust[rows]).sum())}
        for model in ("one", "four"):
            if not (rows & np.isnan(data[0][model])).any():
                entry[model] = interval(np.array([matthews_corrcoef(trust[rows], d[model][rows] > 0) for d in data]))
        if "one" in entry and "four" in entry:
            entry["one_minus_four"] = interval(
                np.array(
                    [
                        matthews_corrcoef(trust[rows], d["one"][rows] > 0)
                        - matthews_corrcoef(trust[rows], d["four"][rows] > 0)
                        for d in data
                    ]
                )
            )
        out[name] = entry
    fewer = [dict(np.load(f)) for f in sorted((OUT / "central_rounds" / w.dataset).glob("s*.npz"))]
    if len(fewer) == len(data):
        score = lambda d, key, rows: matthews_corrcoef(trust[rows], d[key][rows] > 0)
        for name, rows in (("trained", seen_four & trained), ("held_out", seen_four & ~trained)):
            for key in fewer[0]:
                x = np.array([score(d, key, rows) for d in fewer])
                out[name][key] = {
                    **interval(x),
                    "minus_four": interval(x - [score(d, "four", rows) for d in data]),
                    "minus_50_rounds": interval(x - [score(d, "one", rows) for d in data]),
                }
    return out


def interval(x: np.ndarray, centre: float | None = None) -> dict:
    """Mean over splits with a t interval and, for a quantity with a null value, the p-value of the t test."""
    n, mean, se = len(x), float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
    half = float(student.ppf(0.975, n - 1) * se)
    out = {"estimate": mean, "ci": [mean - half, mean + half]}
    if centre is not None:
        out["p_t"] = float(2 * student.sf(abs(mean - centre) / se, n - 1)) if se > 0 else float(mean == centre)
    return out


def per_split_trace(table: np.ndarray, own: np.ndarray) -> np.ndarray:
    return np.array(crossed(others_minus_own(table), own, draws=1)["per_split"])


def unlearn(w: World, splits: int = RATED, methods: tuple[str, ...] = METHODS) -> dict:
    """What a method leaves of the trace of the users that it deletes.

    removed: how much worse the model that unlearned a user fits the user's edges than the models that unlearned others.
    kept:    the trace of a user in models that unlearned others, from bases with and without the user (tasks.unlearn_other).
    left:    kept - removed, the model that unlearned the user against a model of the same method that never saw the user.
    """
    out, p, q = {}, {}, {}
    for method in methods:
        folder, other = (OUT / name / w.dataset / method for name in ("unlearned", "unlearned_other"))
        ready = [s for s in complete(folder, splits, range(GROUPS)) if s in complete(other, splits, range(GROUPS))]
        if len(ready) < 2:
            continue
        own = owner_table(w, ready)
        audit, retrain, never = (
            Audit(w, own, logits(f, ready, range(GROUPS))) for f in (folder, OUT / "models" / w.dataset / "N", other)
        )
        entry, asked = {"splits": len(ready)}, [(g + 1) % GROUPS for g in range(GROUPS)]
        for edges, mask, view in (("trained", w.trained, 0), ("never", ~w.trained, 1)):
            ours, gold, base = (x.tables(mask, view) for x in (audit, retrain, never))
            for k in ("all", "trust", "distrust"):
                removed, target = per_split_trace(ours[k], own), per_split_trace(gold[k], own)
                kept = -per_split_trace(ours[k][:, :, asked] - base[k], own)
                entry[f"{edges}_{k}"] = {
                    "removal": split_level(test(audit, ours[k])),
                    "trace": interval(target),
                    "beyond_retrain": interval(target - removed, 0.0),
                    "kept": interval(kept, 0.0),
                    "left": interval(kept - removed, 0.0),
                    "kept_minus_trace": interval(kept - target, 0.0),
                }
        out[method], p[method], q[method] = (
            entry,
            entry["trained_all"]["removal"]["p"],
            entry["trained_all"]["left"]["p_t"],
        )
    return {
        "methods": out,
        "holm_removal": holm(p),
        "holm_left": holm(q),
        "holm_left_distrust": holm({m: out[m]["trained_distrust"]["left"]["p_t"] for m in out}),
    }


def pair_wins(group: np.ndarray, ours: np.ndarray, gold: np.ndarray, asked: list[int], count: np.ndarray) -> np.ndarray:
    """(users, groups): 1 if released model j fits the user's edges better than reference j, 0.5 for ties; one split.

    `ours`, `gold` are mean fits (users, classes, groups). The class means of pair j are taken over the users outside group j and outside
    group `asked[j]`, whom both models hold.
    """
    share, out = count / np.maximum(count.sum(1, keepdims=True), 1), np.full((len(group), GROUPS), np.nan)
    for j in range(GROUPS):
        outside, d = ~np.isin(group, (j, asked[j])), ours[:, :, j] - gold[:, :, j]
        d = ((d - [d[outside & (count[:, c] > 0), c].mean() for c in (0, 1)]) * share).sum(1)
        out[:, j] = np.where(count.sum(1) > 0, (d > 0) + 0.5 * (d == 0), np.nan)
    return out


def pair_auc_raw(w: World, rows: np.ndarray, ours: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """(users, groups): the observer's AUC with released model j and reference j in one split."""
    return rating_auc(w, rows, ours.astype(float) - gold)


def success_per_split(wins: np.ndarray, own: np.ndarray, asked: list[int]) -> np.ndarray:
    """1/2 + own pair minus the pairs that do not concern the user, per split; `wins` is (splits, users, groups)."""
    values = []
    for x, group in zip(wins, own):
        usable, j = ~np.isnan(x).any(1), np.arange(GROUPS)
        mine = x[np.arange(len(group)), group]
        free = (group[:, None] != j) & (group[:, None] != np.array(asked))
        others = np.where(free, x, 0).sum(1) / free.sum(1)
        values.append(0.5 + (mine - others)[usable].mean())
    return np.array(values)


def crossed_success(wins: np.ndarray, own: np.ndarray, asked: list[int]) -> dict:
    return interval(success_per_split(wins, own, asked), 0.5)


def fits_better(group: np.ndarray, ours: np.ndarray, gold: np.ndarray, count: np.ndarray) -> np.ndarray:
    """(users, 1 + groups): 1 if a released model fits the user's edges better than the retrain without the user's group, 0.5 for ties; one split.

    `ours` holds the mean fits (users, classes, models) of the original model and of the models that unlearned group 0, 1, ...; `gold` those of the
    retrains; `count` the edges per user and class. The class means of a pair are taken over the users that neither request concerns.
    """
    out, share = np.full(ours.shape[::2], np.nan), count / np.maximum(count.sum(1, keepdims=True), 1)
    for g in range(gold.shape[2]):
        for j in range(ours.shape[2]):
            outside = ~np.isin(group, (g, g if j == 0 else j - 1))
            d = ours[:, :, j] - gold[:, :, g]
            d = ((d - [d[outside & (count[:, c] > 0), c].mean() for c in (0, 1)]) * share).sum(1)
            mine = (group == g) & (count.sum(1) > 0)
            out[mine, j] = ((d > 0) + 0.5 * (d == 0))[mine]
    return out


def insiders(w: World, splits: int = RATED, methods: tuple[str, ...] = METHODS) -> dict:
    """The insider on the original and the unlearned models, against the exact retrain without the user's group."""
    folder, out, p = OUT / "models" / w.dataset / "N", {}, {}
    for method in methods:
        theirs = OUT / "unlearned" / w.dataset / method
        ready = [
            s
            for s in complete(theirs, splits, range(GROUPS))
            if s in complete(folder, splits, range(GROUPS)) and s in complete(folder, splits, [BASE])
        ]
        if len(ready) < 2:
            continue
        own = owner_table(w, ready)
        gold, count = Audit(w, own, logits(folder, ready, range(GROUPS))).means(w.trained, 0)
        ours = np.concatenate(
            [
                Audit(w, own, logits(*x)).means(w.trained, 0)[0]
                for x in ((folder, ready, [BASE]), (theirs, ready, range(GROUPS)))
            ],
            3,
        )
        table = np.stack([fits_better(own[i], ours[i], gold[i], count[i]) for i in range(len(ready))])
        five, mine = table[:, :, 1:], np.take_along_axis(table[:, :, 1:], own[..., None], 2)[..., 0]
        out.setdefault("original", interval(np.nanmean(table[:, :, 0], 1)))
        out[method] = {
            "splits": len(ready),
            "own_minus_others": split_level(crossed(-others_minus_own(five), own)),
            "own": interval(np.nanmean(mine, 1)),
            "others": interval(np.nanmean((five.sum(2) - mine) / (GROUPS - 1), 1)),
        }
        p[method] = out[method]["own_minus_others"]["p"]
    return {**out, "holm": holm(p), "left": insider_left(w, splits, methods)}


def insider_splits(
    w: World, splits: int = RATED, methods: tuple[str, ...] = METHODS
) -> dict[str, tuple[list[int], np.ndarray]]:
    """Splits and success per split of the insider with a reference that never saw the user: the same method on the retrain, or the retrain itself for the original model."""
    base, asked, out = OUT / "models" / w.dataset / "N", [(g + 1) % GROUPS for g in range(GROUPS)], {}
    mean = lambda folder, ready, groups: Audit(w, owner_table(w, ready), logits(folder, ready, groups)).means(
        w.trained, 0
    )
    ready = [s for s in complete(base, WITH_ORIGINAL, [BASE]) if s in complete(base, WITH_ORIGINAL, range(GROUPS))]
    (gold, count), (original, _) = mean(base, ready, range(GROUPS)), mean(base, ready, [BASE])
    own, same = owner_table(w, ready), list(range(GROUPS))
    out["original"] = (
        ready,
        success_per_split(
            np.stack(
                [
                    pair_wins(own[i], np.repeat(original[i], GROUPS, 2), gold[i], same, count[i])
                    for i in range(len(ready))
                ]
            ),
            own,
            same,
        ),
    )
    for method in methods:
        ours, other = (OUT / name / w.dataset / method for name in ("unlearned", "unlearned_other"))
        ready = [s for s in complete(ours, splits, range(GROUPS)) if s in complete(other, splits, range(GROUPS))]
        if len(ready) > 1:
            (a, count), (b, _), own = (
                mean(ours, ready, range(GROUPS)),
                mean(other, ready, range(GROUPS)),
                owner_table(w, ready),
            )
            out[method] = (
                ready,
                success_per_split(
                    np.stack([pair_wins(own[i], a[i], b[i], asked, count[i]) for i in range(len(ready))]), own, asked
                ),
            )
    return out


def insider_left(w: World, splits: int = RATED, methods: tuple[str, ...] = METHODS) -> dict:
    out = {
        name: {"splits": len(ready), **interval(x, 0.5)}
        for name, (ready, x) in insider_splits(w, splits, methods).items()
    }
    return {**out, "holm": holm({m: out[m]["p_t"] for m in methods if m in out})}


def leak_tables(
    w: World, splits: int, source: str, methods: tuple[str, ...]
) -> tuple[list[int], dict[str, np.ndarray]]:
    """Splits and, per score, (splits, users, models): the AUC of planted edges under a model minus the user's own retrain. The models are the original and five per method."""
    files: dict[int, list[Path]] = {}
    for f in sorted((OUT / source / w.dataset).glob("s*_*of*.npz")):
        files.setdefault(int(f.name[1:4]), []).append(f)
    ready = [s for s, fs in files.items() if s < splits and len(fs) == int(fs[0].stem.split("of")[1])]
    if not ready:
        return [], {}
    if tuple(np.load(files[ready[0]][0])["methods"].tolist()) != tuple(methods):
        raise ValueError("the files hold other methods")
    out = {}
    for key in (k for k in np.load(files[ready[0]][0]).files if k not in ("users", "groups", "methods")):
        parts = [[np.load(f)[key] for f in files[s] if key in np.load(f).files] for s in ready]
        out[key] = np.stack([np.nanmax(np.stack(x), 0) if len(x) > 1 else x[0] for x in parts]).astype(
            float
        )  # every user is in one part
    return ready, out


def leaks(w: World, splits: int = RATED, source: str = "leak", methods: tuple[str, ...] = METHODS) -> dict:
    """Planted edges on released models: the model of the user's own request against the models of the requests of others."""
    out, p = {}, {}
    ready, tables = leak_tables(w, splits, source, methods)
    if not ready:
        return out
    own = owner_table(w, ready)
    for key, table in tables.items():
        result = {"original": interval(np.nanmean(table[:, :, 0], 1))}
        for k, method in enumerate(methods):
            five = table[:, :, 1 + k * GROUPS : 1 + (k + 1) * GROUPS]
            if np.isnan(five).all():
                continue
            mine = np.take_along_axis(five, own[..., None], 2)[..., 0]
            result[method] = {
                "own_minus_others": split_level(crossed(-others_minus_own(five), own)),
                "own": interval(np.nanmean(mine, 1)),
                "others": interval(np.nanmean((five.sum(2) - mine) / (GROUPS - 1), 1)),
            }
        out[key] = result
    for name in ("none_logit", "half_logit"):
        for method in methods:
            if method in out.get(name, {}):
                p[f"{name}:{method}"] = out[name][method]["own_minus_others"]["p"]
    return {"splits": len(ready), "scores": out, "holm": holm(p)}


def requests(w: World, splits: int = RATED) -> dict:
    """How far two methods go: the steps of gradient ascent before it stops, and the users whose state GNNDelete's last operator replaces.

    The second share is also given for the deleted users and, in the runs of unlearn_other, for the users whom the method never saw. The last
    value is the share of the deleted users' trained edges for which GNNDelete's model predicts trust.
    """
    kept = OUT / "packed" / f"{w.dataset}_requests.json"
    if kept.exists():
        return json.loads(kept.read_text())
    active, steps, reach, deleted, never, trusting = np.unique(np.r_[w.src, w.dst]), [], [], [], [], []
    for s, g in ((s, g) for s in range(splits) for g in range(GROUPS)):
        name, other = f"s{s:03d}_g{g}.npz", OUT / "unlearned_other" / w.dataset / "gnndelete" / f"s{s:03d}_g{g}.npz"
        ascent, delete = (OUT / "unlearned" / w.dataset / m / name for m in ("ascent", "gnndelete"))
        if ascent.exists():
            with np.load(ascent) as z:
                steps.append(int(z["epochs"]))
        if delete.exists():
            with np.load(delete) as z:
                reach.append(float(z["masks"][-1][active].mean()))
                deleted.append(float(z["masks"][-1][w.members(s, g)].mean()))
                trusting.append(float((z["logits"][0, w.trained & np.isin(w.owner, w.members(s, g))] > 0).mean()))
        if other.exists():
            with np.load(other) as z:
                never.append(float(z["masks"][-1][w.members(s, g)].mean()))
    if not steps or not reach:
        return {}
    share = {
        "mean": float(np.mean(reach)),
        "smallest": min(reach),
        "largest": max(reach),
        "deleted": float(np.mean(deleted)),
        "never_seen": float(np.mean(never)) if never else None,
    }
    return {
        "requests": len(steps),
        "ascent_steps": {str(n): steps.count(n) for n in sorted(set(steps))},
        "gnndelete_reach": share,
        "gnndelete_trust": float(np.mean(trusting)),
    }


def utility(w: World, splits: int = RATED) -> dict:
    """Matthews correlation on the last snapshots' edges that touch no audited user, read without the last snapshot."""
    test_rows = ~w.trained & ~w.touches
    truth = w.trust[test_rows]
    score = lambda raw: np.array(
        [[matthews_corrcoef(truth, raw[s, m, 0, test_rows] > 0) for m in range(raw.shape[1])] for s in range(len(raw))]
    ).mean(1)
    out, models = {"edges": int(test_rows.sum()), "distrust": int((truth == 0).sum())}, OUT / "models" / w.dataset
    for name, folder, groups, tail in [
        ("original", models / "N", [BASE], ""),
        ("retrain", models / "N", range(GROUPS), ""),
        *[(m, OUT / "unlearned" / w.dataset / m, range(GROUPS), "") for m in METHODS],
        ("no_class_weights", models / "U", range(GROUPS), ""),
        ("rounds_100", models / "L", range(GROUPS), "_r100"),
        ("rounds_150", models / "L", range(GROUPS), ""),
    ]:
        ready = complete(folder, splits, groups, tail)
        if len(ready) > 1:
            out[name] = {"splits": len(ready), **interval(score(logits(folder, ready, groups, tail)))}
    return out


SECTIONS = {
    f.__name__: f
    for f in (
        trace,
        dose,
        attacks,
        ratings,
        unlearn,
        insiders,
        leaks,
        requests,
        link,
        current,
        current_control,
        newusers,
        utility,
        central,
    )
}


def run(graph: str, sections: list[str]) -> None:
    """Compute the sections (default: all) for one graph and write one file for each."""
    w = World(graph)
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in sections or SECTIONS:
        if name not in SECTIONS:
            raise SystemExit(f"there is no section {name!r}; the sections are: {' '.join(SECTIONS)}")
        (RESULTS / f"{w.dataset}_{name}.json").write_text(json.dumps(tidy(SECTIONS[name](w)), indent=1))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:])
