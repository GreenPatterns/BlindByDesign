"""Crossed tests on the published evaluations and trust models (package published), as fixed in docs/PLAN.md. Writes cases.json."""

from __future__ import annotations

import json

import numpy as np

from blindbydesign.analysis.planned import Audit, base_loss, brief, higher_share, interval, trace_of
from blindbydesign.core.crossed_test import crossed, others_minus_own
from blindbydesign.core.world import GROUPS, World
from blindbydesign.paths import OUT, RESULTS

CASES = OUT / "cases"


def files(name: str) -> list[dict[str, np.ndarray]]:
    return [dict(np.load(f)) for f in sorted((CASES / name).glob("s*.npz"))]


def levels(table: np.ndarray, own: np.ndarray) -> dict:
    """`table` is splits x units x (five models, original). Mean score under the original, the holders and the retrains."""
    five = table[..., :GROUPS]
    retrain = np.take_along_axis(five, own[..., None], 2)[..., 0]
    holders = (five.sum(2) - retrain) / (GROUPS - 1)
    over = lambda x: interval(np.nanmean(x, 1))
    return {
        "original": over(table[..., GROUPS]),
        "holders": over(holders),
        "retrain": over(retrain),
        "original_minus_retrain": over(table[..., GROUPS] - retrain),
        "holders_minus_retrain": brief(crossed(others_minus_own(five), own)),
    }


def evaluation(name: str) -> dict:
    data = files(name)
    own = np.tile(np.arange(GROUPS), (len(data), 1))
    out = {
        "splits": len(data),
        "forget_set": int(len(data[0]["group"])),
        "utility_original": float(np.mean([d["utility"][GROUPS] for d in data])),
        "utility_retrain": float(np.mean([d["utility"][:GROUPS] for d in data])),
    }
    for key in data[0]:
        if key.startswith("stat_"):
            out[key[5:]] = levels(np.stack([d[key] for d in data]), own)
        if key.startswith("edge_"):
            table, group = np.stack([d[key][:, :GROUPS] for d in data]), np.stack([d["group"] for d in data])
            centred = table - table.mean(1, keepdims=True)
            out[key] = {
                "higher_under_holders": brief(crossed(higher_share(centred), group, centre=0.5)),
                "difference": brief(crossed(others_minus_own(centred), group)),
                "spread_between_edges": float(table.std(1).mean()),
            }
    if "original_on_original_graph" in data[0]:
        out["original_on_original_graph"] = interval(np.array([float(d["original_on_original_graph"]) for d in data]))
    return out


def whole(name: str) -> dict:
    """The original model against the exact retrain of the whole request (cases/whole_request.py), paired over the splits.

    The range of a published score is positive if the exact retrain gets the better result. That is a lower attack score for
    IDEA and Lethe, and a higher one for the scores of GNNDelete, which all rise with better forgetting.
    """
    sign = -1 if "gnndelete" in name else 1
    data = files(name)
    column = lambda key: np.stack([d[key].reshape(-1, 2)[0] for d in data]).astype(
        float
    )  # splits x (retrain, original)
    both = lambda x: {"original": interval(x[:, 1]), "retrain": interval(x[:, 0])}

    def score(x: np.ndarray) -> dict:
        d = sign * (x[:, 1] - x[:, 0])
        return {**both(x), "range": interval(d, 0.0), "range_of_single_splits": [float(d.min()), float(d.max())]}

    out = {
        "splits": len(data),
        **{key.removeprefix("stat_"): score(column(key)) for key in data[0] if key.startswith("stat_")},
    }
    if "utility" in data[0]:
        x = column("utility")
        out["utility"] = {**both(x), "original_minus_retrain": interval(x[:, 1] - x[:, 0], 0.0)}
    if (
        "original_on_original_graph" in data[0]
    ):  # the original model read before and after the edges leave the input graph
        before = np.array([float(d["original_on_original_graph"]) for d in data])
        out["original_on_original_graph"], out["effect_of_the_graph"] = (
            interval(before),
            interval(before - column("stat_attack")[:, 1]),
        )
    return out


def method(name: str) -> dict:
    """IDEA's own unlearning next to the original model and the exact retrain (cases/idea_method.py), paired over the splits."""
    data = files(name)
    models = sorted({k.removeprefix("utility_") for k in data[0] if k.startswith("utility_")})
    column = lambda key: np.array([float(d[key]) for d in data])
    out = {"splits": len(data), "utility": {m: interval(column(f"utility_{m}")) for m in models}, "auc": {}}
    for form in ("probability", "output", "log", "twice"):
        x = {m: column(f"auc_{form}_{m}") for m in models}
        out["auc"][form] = {m: interval(v) for m, v in x.items()} | {
            f"{m}_minus_retrain": interval(x[m] - x["retrain"], 0.0) for m in models if m != "retrain"
        }
    return out | {f"mean_{k}": float(column(k).mean()) for k in ("change", "to_retrain", "noise", "weights")}


def trustguard(dataset: str) -> dict:
    w, data = World(dataset), files(f"trustguard_{dataset}")
    own = np.stack([d["groups"] for d in data])
    trained = data[0]["trained"]
    audit = Audit(w, own, np.stack([d["logits"][:GROUPS, None] for d in data]))
    return {
        "splits": len(data),
        "largest_difference_of_deleted_embeddings": float(max(d["isolated"].max() for d in data)),
        "link_attack": levels(np.stack([d["auc"] for d in data]).astype(float), own),
        "trace": {k: brief(v) for k, v in trace_of(audit, 0, trained).items()},
        "never": {k: brief(v) for k, v in trace_of(audit, 0, ~trained).items()},
        "membership": brief(crossed(higher_share(audit.tables(trained, 0)["all"]), own, centre=0.5)),
        "base_loss": base_loss(audit, trained, 0),
    }


def main() -> None:
    out = {}
    for folder in sorted(p.name for p in CASES.iterdir() if p.is_dir()):
        if len(list((CASES / folder).glob("s*.npz"))) > 1:
            out[folder] = (
                trustguard(folder.split("_")[1])
                if folder.startswith("trustguard")
                else method(folder)
                if folder.startswith("method")
                else whole(folder)
                if folder.startswith("whole")
                else evaluation(folder)
            )
    out["blindness"] = [json.loads(f.read_text()) for f in sorted(CASES.glob("blindness_*.json"))]
    out["isolated"] = (
        json.loads((CASES / "isolated_idea.json").read_text()) if (CASES / "isolated_idea.json").exists() else {}
    )
    path = RESULTS / "cases.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
