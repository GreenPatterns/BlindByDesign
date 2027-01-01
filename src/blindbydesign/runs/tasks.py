"""The runs of the experiments. Each one writes one file into the folder of the experiment (BBD_OUT) and raises NotReady while an input is missing.

runner.py calls a run by its name and arguments, for example train("bitcoinotc", "N", 0, 3); schedule.py lists all runs of the paper.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from blindbydesign.attacks.current_graph import audit as current_audit
from blindbydesign.attacks.link_attack import audit as link_audit
from blindbydesign.attacks.link_attack import audit_shifted
from blindbydesign.attacks.observer import RatingReader
from blindbydesign.attacks.partner_search import Target, auc_rows, by_direction, pair_auc, reduce
from blindbydesign.core.world import ARMS, BASE, GROUPS, ROUNDS, World, feature_seed, init_seed
from blindbydesign.models import fast_trainer as ft
from blindbydesign.models.centralized import next_snapshot_logits, seen
from blindbydesign.models.readout import EdgeReader
from blindbydesign.paths import OUT, RESULTS, SRC
from blindbydesign.unlearning.methods import METHODS, SETTINGS, request


class NotReady(Exception):
    pass


world = lru_cache(maxsize=2)(World)


@lru_cache(maxsize=2)
def reader(dataset: str) -> EdgeReader:
    return EdgeReader(world(dataset))


@lru_cache(maxsize=2)
def backbone(dataset: str) -> ft.Backbone:
    return ft.Backbone(world(dataset).initial_model(0))


def model_path(dataset: str, arm: str, split: int, group: int, rounds: int | None = None) -> Path:
    """Arm "two" has the models of `train_two`."""
    tail = "" if rounds is None or rounds == ARMS[arm].rounds else f"_r{rounds}"
    return OUT / "models" / dataset / arm / f"s{split:03d}_g{group}{tail}.npz"


def save(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez(part, **arrays)
    part.replace(path)


def load(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise NotReady(path.name)
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def weights(path: Path) -> torch.Tensor:
    return torch.from_numpy(load(path)["flat"])


def named(dataset: str, arrays: dict) -> dict:
    """Parameters of a stored model by name, with GNNDelete's operators if it has any."""
    p = backbone(dataset).named(torch.as_tensor(arrays["flat"]))
    if "masks" in arrays:
        p["operators"] = [
            (torch.from_numpy(m), torch.from_numpy(arrays[f"operator{i}"])) for i, m in enumerate(arrays["masks"])
        ]
    return p


def release(dataset: str, split: int, path: Path, flat: torch.Tensor, **extra) -> None:
    """Store a model with the logit of every edge on the full input of its split."""
    w = world(dataset)
    features = w.features(np.ones(len(w.src), bool), feature_seed(split))
    logits = reader(dataset)(backbone(dataset), named(dataset, {"flat": flat, **extra}), features)
    if not (torch.isfinite(flat).all() and np.isfinite(logits).all()):
        raise FloatingPointError(path.name)
    save(path, flat=flat.numpy().astype(np.float32), logits=logits.astype(np.float32), **extra)


def train(dataset: str, arm: str, split: int, group: int) -> None:
    """One model from scratch, without the edges of `group` (BASE: with all edges)."""
    w, how, b = world(dataset), ARMS[arm], backbone(dataset)
    keep = w.without(w.members(split, group))
    features = w.features(keep, feature_seed(split))
    data = ft.prepare(w, keep, w.loss_count(how, split), how.class_weights)
    run = lambda start, rounds: ft.train(
        b, start, features, data, rounds, w.args.epochs, w.args.lr, w.args.weight_decay
    )
    if how.rounds == ROUNDS:
        model = w.initial_model(init_seed(split, group))
        release(dataset, split, model_path(dataset, arm, split, group), run(b.flatten(model.state_dict()), ROUNDS))
        return
    flat = weights(
        model_path(dataset, "N", split, group)
    )  # local optimizers start fresh every round, so this continues arm N exactly
    for rounds in range(2 * ROUNDS, how.rounds + 1, ROUNDS):
        flat = run(flat, ROUNDS)
        release(dataset, split, model_path(dataset, arm, split, group, rounds), flat)


def train_two(dataset: str, split: int, group: int) -> None:
    """One model from scratch as in arm N, without the edges of `group` and of the next group; it starts from the weights of the arm N model without `group`."""
    w, b = world(dataset), backbone(dataset)
    keep = w.without(np.concatenate([w.members(split, group), w.members(split, (group + 1) % GROUPS)]))
    features, how = w.features(keep, feature_seed(split)), ARMS["N"]
    data = ft.prepare(w, keep, w.loss_count(how, split), how.class_weights)
    start = b.flatten(w.initial_model(init_seed(split, group)).state_dict())
    release(
        dataset,
        split,
        model_path(dataset, "two", split, group),
        ft.train(b, start, features, data, how.rounds, w.args.epochs, w.args.lr, w.args.weight_decay),
    )


def attack(dataset: str, arm: str, split: int, wanted: int = 1, rounds: int | None = None) -> None:
    """Stranger and acquaintance: AUC of planted edges for every audited user under the five models of a split. `wanted` = 0: search for distrust partners."""
    w, b = world(dataset), backbone(dataset)
    models = [named(dataset, load(model_path(dataset, arm, split, g, rounds))) for g in range(GROUPS)]
    tables: dict[str, np.ndarray] = {}
    for i, user in enumerate(w.users):
        for prefix, known in (("none", False), ("half", True)):
            target = Target(w, int(user), split, known, wanted=wanted)
            if not target.usable:
                continue
            for name, table in reduce(target, target.scores(b, models, placebo=True, pooled=not known)).items():
                key = f"{prefix}_{name}"
                tables.setdefault(key, np.full((len(w.users), GROUPS + 1, GROUPS), np.nan, dtype=np.float32))[i] = table
    folder = OUT / ("attack" if wanted else "search") / dataset / (arm + (f"_r{rounds}" if rounds else ""))
    save(folder / f"s{split:03d}.npz", users=w.users, groups=w.groups(split), **tables)


def search(dataset: str, arm: str, split: int, rounds: int = 0) -> None:
    """The stranger and the acquaintance search for distrust partners: they plant a distrust edge and look for a low trust logit."""
    attack(dataset, arm, split, 0, rounds or None)


def search_direction(dataset: str, split: int) -> None:
    """The stranger's search for distrust partners, split into partners whom the user distrusted and partners who only distrusted the user."""
    w, b, tables = world(dataset), backbone(dataset), {}
    models = [named(dataset, load(model_path(dataset, "N", split, g))) for g in range(GROUPS)]
    for i, user in enumerate(w.users):
        target = Target(w, int(user), split, False, wanted=0)
        if target.usable:
            for name, table in by_direction(
                target, target.scores(b, models, placebo=False, pooled=False)["logit"]
            ).items():
                tables.setdefault(name, np.full((len(w.users), GROUPS + 1, GROUPS), np.nan, dtype=np.float32))[i] = (
                    table
                )
    save(OUT / "search_direction" / dataset / f"s{split:03d}.npz", users=w.users, groups=w.groups(split), **tables)


def unlearn(dataset: str, split: int, group: int, method: str) -> None:
    w = world(dataset)
    base = weights(model_path(dataset, "N", split, BASE))
    out = METHODS[method](
        request(w, backbone(dataset), base, w.members(split, group), feature_seed(split), 10 * split + group)
    )
    release(dataset, split, unlearned_path(dataset, split, group, method), **out)


def unlearned_path(dataset: str, split: int, group: int, method: str) -> Path:
    return OUT / "unlearned" / dataset / method / f"s{split:03d}_g{group}.npz"


def other_path(dataset: str, split: int, group: int, method: str) -> Path:
    return OUT / "unlearned_other" / dataset / method / f"s{split:03d}_g{group}.npz"


def unlearn_other(dataset: str, split: int, group: int, method: str) -> None:
    """The method on a base that never saw `group`: the exact retrain without `group` unlearns the next group.

    `unlearn` runs the same request, with the same seed, on the original model. Here the edges of `group` are absent from all data that the
    method reads, or fine-tuning would train on them after all. The two results differ in whether `group` was ever used, so the fit of its
    users shows what the method leaves of the trace of users whom the request does not concern.
    """
    w, asked = world(dataset), (group + 1) % GROUPS
    base = weights(model_path(dataset, "N", split, group))
    out = METHODS[method](
        request(
            w,
            backbone(dataset),
            base,
            w.members(split, asked),
            feature_seed(split),
            10 * split + asked,
            absent=w.members(split, group),
        )
    )
    release(dataset, split, other_path(dataset, split, group, method), **out)


def chosen(dataset: str, split: int, group: int, size: int) -> np.ndarray:
    """All users of a group, or `size` of them that have a trained edge, drawn at random."""
    w, users = world(dataset), world(dataset).members(split, group)
    if not size:
        return users
    active = users[np.isin(users, w.owner[w.trained])]
    return np.sort(np.random.default_rng([9, split, group]).permutation(active)[:size])


def tuned(dataset: str, split: int, group: int, setting: str, other: int = 0, size: int = 0) -> None:
    """A method with one of the settings of unlearn.SETTINGS, for a whole group or for `size` users of it. `other` = 1: as in `unlearn_other`."""
    method, options = SETTINGS[setting]
    w, asked, tail = world(dataset), (group + other) % GROUPS, f"_{size}" if size else ""
    base = weights(model_path(dataset, "N", split, group if other else BASE))
    r = request(
        w,
        backbone(dataset),
        base,
        chosen(dataset, split, asked, size),
        feature_seed(split),
        10 * split + asked,
        absent=w.members(split, group) if other else None,
    )
    release(
        dataset,
        split,
        (other_path if other else unlearned_path)(dataset, split, group, setting + tail),
        **METHODS[method](r, **options),
    )


def released(dataset: str, chosen_settings: int) -> list[str]:
    """Folders of the released models: every method with its first setting, or with the setting that select_settings.py picked."""
    if not chosen_settings:
        return list(METHODS)
    path = RESULTS / f"{dataset}_selected.json"
    if not path.exists():
        raise NotReady(path.name)
    return list(json.loads(path.read_text())["folders"].values())


def leak(dataset: str, split: int, part: int, parts: int, wanted: int = 1, selected: int = 0) -> None:
    """Stranger and acquaintance on the original and the unlearned models, calibrated by the retrain without the user's group.

    Per user: entry (method, g) is the AUC of the score difference between the model that unlearned group g and the
    retrain; the row "original" holds the model that unlearned nothing.
    """
    w, b, names = world(dataset), backbone(dataset), released(dataset, selected)
    retrains = [named(dataset, load(model_path(dataset, "N", split, g))) for g in range(GROUPS)]
    models = [named(dataset, load(model_path(dataset, "N", split, BASE)))]
    models += [named(dataset, load(unlearned_path(dataset, split, g, m))) for m in names for g in range(GROUPS)]
    tables: dict[str, np.ndarray] = {}
    for i, (user, group) in list(enumerate(zip(w.users, w.groups(split))))[part::parts]:
        for prefix, known in (("none", False), ("half", True)):
            target = Target(w, int(user), split, known, wanted=wanted)
            if not target.usable:
                continue
            scores = target.scores(b, [retrains[group], *models], placebo=True, pooled=False)
            for name in ("logit", "placebo_logit"):
                s = scores[name]
                auc = auc_rows(s[1:] - s[0], target.labels)
                key = f"{prefix}_{name}"
                tables.setdefault(key, np.full((len(w.users), 1 + len(names) * GROUPS), np.nan, np.float32))[i] = auc
    save(
        OUT
        / (("leak" if wanted else "search_leak") + ("_selected" if selected else ""))
        / dataset
        / f"s{split:03d}_{part}of{parts}.npz",
        users=w.users,
        groups=w.groups(split),
        methods=np.array(names),
        **tables,
    )


@lru_cache(maxsize=2)
def rating_reader(dataset: str) -> RatingReader:
    return RatingReader(world(dataset))


def _ratings(dataset: str, split: int, models: list[dict]) -> dict[str, np.ndarray]:
    w, r = world(dataset), rating_reader(dataset)
    features = w.features(np.ones(len(w.src), bool), feature_seed(split))
    return {
        "rows": r.rows,
        "groups": w.groups(split),
        "logits": np.stack([r(backbone(dataset), p, features) for p in models]).astype(np.float32),
    }


def rating(dataset: str, arm: str, split: int) -> None:
    """The observer: trust logits of the audited users' edges with the ratings hidden, under the five models of a split."""
    models = [named(dataset, load(model_path(dataset, arm, split, g))) for g in range(GROUPS)]
    save(OUT / "rating" / dataset / arm / f"s{split:03d}.npz", **_ratings(dataset, split, models))


def rating_unlearned(dataset: str, split: int) -> None:
    """The observer on the original model and on every unlearned model; the retrains are those of arm N."""
    names = list(METHODS)
    models = [named(dataset, load(model_path(dataset, "N", split, BASE)))]
    models += [named(dataset, load(unlearned_path(dataset, split, g, m))) for m in names for g in range(GROUPS)]
    save(
        OUT / "rating" / dataset / "unlearned" / f"s{split:03d}.npz",
        methods=np.array(names),
        **_ratings(dataset, split, models),
    )


def rating_other(dataset: str, split: int) -> None:
    """The observer on the models of `unlearn_other`."""
    names = list(METHODS)
    models = [named(dataset, load(other_path(dataset, split, g, m))) for m in names for g in range(GROUPS)]
    save(
        OUT / "rating" / dataset / "other" / f"s{split:03d}.npz",
        methods=np.array(names),
        **_ratings(dataset, split, models),
    )


def rating_two(dataset: str, split: int) -> None:
    """The observer on the models of `train_two`."""
    save(
        OUT / "rating" / dataset / "two" / f"s{split:03d}.npz",
        **_ratings(dataset, split, [named(dataset, load(model_path(dataset, "two", split, g))) for g in range(GROUPS)]),
    )


def rating_original(dataset: str, split: int) -> None:
    """The observer on the original model alone."""
    save(
        OUT / "rating" / dataset / "original" / f"s{split:03d}.npz",
        **_ratings(dataset, split, [named(dataset, load(model_path(dataset, "N", split, BASE)))]),
    )


def link(dataset: str, split: int, unlearned: int, selected: int = 0) -> None:
    """The usual link attack on the graph after each request: five retrains, the original and, if asked, the unlearned models."""
    w, names = world(dataset), released(dataset, selected)
    shared = [named(dataset, load(model_path(dataset, "N", split, g))) for g in (*range(GROUPS), BASE)]
    out = {}
    for g in range(GROUPS):
        models = shared + (
            [named(dataset, load(unlearned_path(dataset, split, g, m))) for m in names] if unlearned else []
        )
        out.update({f"{k}_{g}": v for k, v in link_audit(w, backbone(dataset), split, g, models).items()})
    save(
        OUT / ("link_selected" if selected else "link") / dataset / f"s{split:03d}.npz",
        models=np.array([f"without_{g}" for g in range(GROUPS)] + ["original"] + (names if unlearned else [])),
        **out,
    )


def link_control(dataset: str, split: int) -> None:
    """The usual link attack with a reference on the current graph of the next group, whose retrain did train on the user."""
    models = [named(dataset, load(model_path(dataset, "N", split, g))) for g in range(GROUPS)]
    save(
        OUT / "link_control" / dataset / f"s{split:03d}.npz",
        pairs=audit_shifted(world(dataset), backbone(dataset), split, models),
    )


def link_dose(dataset: str, arm: str, split: int) -> None:
    """The usual link attack under the five models of a split in which the audited edges have a higher weight."""
    w = world(dataset)
    models, out = [named(dataset, load(model_path(dataset, arm, split, g))) for g in range(GROUPS)], {}
    for g in range(GROUPS):
        out.update({f"{k}_{g}": v for k, v in link_audit(w, backbone(dataset), split, g, models).items()})
    save(
        OUT / "link" / dataset / arm / f"s{split:03d}.npz",
        models=np.array([f"without_{g}" for g in range(GROUPS)]),
        **out,
    )


def current(dataset: str, split: int, part: int, parts: int, unlearned: int) -> None:
    """All four adversaries on the exact current graph: five retrains and, if asked, the original and the unlearned models."""
    w, b, names = world(dataset), backbone(dataset), list(METHODS) if unlearned else []
    models = [named(dataset, load(model_path(dataset, "N", split, g))) for g in range(GROUPS)]
    if unlearned:
        models.append(named(dataset, load(model_path(dataset, "N", split, BASE))))
        models += [named(dataset, load(unlearned_path(dataset, split, g, m))) for m in names for g in range(GROUPS)]
    found, group, out = current_audit(w, b, split, models, range(len(w.users))[part::parts]), w.groups(split), {}
    for name in ("stranger", "acquaintance"):
        out[f"{name}_pairs"] = np.full((len(w.users), GROUPS, GROUPS), np.nan, np.float32)  # as in `attack`
        out[f"{name}_released"] = np.full((len(w.users), len(models) - GROUPS), np.nan, np.float32)  # as in `leak`
        for i, (score, labels) in found[name].items():
            out[f"{name}_pairs"][i] = pair_auc(score[:GROUPS], labels)
            if unlearned:
                out[f"{name}_released"][i] = auc_rows(score[GROUPS:] - score[group[i]], labels)
    save(
        OUT / "current" / dataset / f"s{split:03d}_{part}of{parts}.npz",
        users=w.users,
        groups=group,
        methods=np.array(names),
        observer=found["observer"].astype(np.float32),
        insider=found["insider"].astype(np.float32),
        **out,
    )


def search_current(dataset: str, split: int, shift: int) -> None:
    """The search for distrust partners on the exact current graph (`shift` 0) and its control (`shift` 1), as in `current` and `current_control`."""
    w, b = world(dataset), backbone(dataset)
    models = [named(dataset, load(model_path(dataset, "N", split, g))) for g in range(GROUPS)]
    found, out = current_audit(w, b, split, models, range(len(w.users)), shift=shift, wanted=0), {}
    for name in ("stranger", "acquaintance"):
        out[f"{name}_pairs"] = np.full((len(w.users), GROUPS, GROUPS), np.nan, np.float32)
        for i, (score, labels) in found[name].items():
            out[f"{name}_pairs"][i] = pair_auc(score, labels)
    save(
        OUT / ("search_control" if shift else "search_current") / dataset / f"s{split:03d}.npz",
        users=w.users,
        groups=w.groups(split),
        **out,
    )


def current_control(dataset: str, split: int, part: int, parts: int) -> None:
    """All four adversaries on the current graph of the next group, whose retrain did train on the user: the control for `current`."""
    w, b = world(dataset), backbone(dataset)
    models = [named(dataset, load(model_path(dataset, "N", split, g))) for g in range(GROUPS)]
    found, out = current_audit(w, b, split, models, range(len(w.users))[part::parts], shift=1), {}
    for name in ("stranger", "acquaintance"):
        out[f"{name}_pairs"] = np.full((len(w.users), GROUPS, GROUPS), np.nan, np.float32)
        for i, (score, labels) in found[name].items():
            out[f"{name}_pairs"][i] = pair_auc(score, labels)
    save(
        OUT / "current_control" / dataset / f"s{split:03d}_{part}of{parts}.npz",
        users=w.users,
        groups=w.groups(split),
        methods=np.array([]),
        observer=found["observer"].astype(np.float32),
        insider=found["insider"].astype(np.float32),
        **out,
    )


def one_client(
    dataset: str, split: int
) -> tuple[World, World, torch.Tensor, ft.Backbone, torch.Tensor, Callable[[torch.Tensor, int], torch.Tensor]]:
    """The four clients, their data at a single client, the input features, the model, its starting weights and the training."""
    four, one = world(dataset), World(dataset, clients=1)
    if not (np.array_equal(four.src, one.src) and np.array_equal(four.dst, one.dst)):
        raise ValueError("the edge order depends on the number of clients")
    every, count = np.ones(len(four.src), bool), four.trained.astype(float)
    features, b = four.features(every, feature_seed(split)), ft.Backbone(one.initial_model(0))
    data = ft.prepare(one, every, count, True)
    run = lambda flat, rounds: ft.train(
        b, flat, features, data, rounds, one.args.epochs, one.args.lr, one.args.weight_decay
    )
    return four, one, features, b, b.flatten(one.initial_model(init_seed(split, BASE)).state_dict()), run


def central(dataset: str, split: int) -> None:
    """One client against four: the same edges in the loss, the same input features, the same edges scored."""
    four, one, features, b, flat, run = one_client(dataset, split)
    flat, b4 = run(flat, 50), backbone(dataset)
    save(
        OUT / "central" / dataset / f"s{split:03d}.npz",
        flat=flat.numpy(),
        one=next_snapshot_logits(one, b, b.named(flat), features).astype(np.float32),
        four=next_snapshot_logits(four, b4, b4.named(weights(model_path(dataset, "N", split, BASE))), features).astype(
            np.float32
        ),
        seen_four=seen(four),
        seen_one=seen(one),
        trained=four.trained,
        trust=four.trust,
        client=four.client,
        snap=four.snap,
        snap_one=one.snap,
    )


def central_rounds(dataset: str, split: int, *stops: int) -> None:
    """The model of `central` after fewer rounds. One client takes 40 steps per round, each of the four clients 6 or 8."""
    _, one, features, b, flat, run = one_client(dataset, split)
    done, out = 0, {}
    for rounds in sorted(stops):
        flat, done = run(flat, rounds - done), rounds
        out[f"one_r{rounds}"] = next_snapshot_logits(one, b, b.named(flat), features).astype(np.float32)
    save(OUT / "central_rounds" / dataset / f"s{split:03d}.npz", **out)


def central_average(dataset: str, split: int) -> None:
    """One client whose weights are averaged over the last 10 and the last 25 of its 50 rounds, next to its last weights and the four clients."""
    _, one, features, b, flat, run = one_client(dataset, split)
    total = {k: torch.zeros(len(flat), dtype=torch.float64) for k in (10, 25)}
    for done in range(1, 51):
        flat = run(flat, 1)
        for k in total:
            if done > 50 - k:
                total[k] += flat / k
    four, b4 = world(dataset), backbone(dataset)
    read = lambda x: next_snapshot_logits(one, b, b.named(x.float()), features).astype(np.float32)
    save(
        OUT / "central_average" / dataset / f"s{split:03d}.npz",
        one=read(flat),
        **{f"last{k}": read(v) for k, v in total.items()},
        four=next_snapshot_logits(four, b4, b4.named(weights(model_path(dataset, "N", split, BASE))), features).astype(
            np.float32
        ),
    )


def rating_tuned(dataset: str, split: int, setting: str) -> None:
    """The observer on the models of `tuned` with one setting: after each request, from the original model and from the retrains."""
    models = [
        named(dataset, load(path(dataset, split, g, setting)))
        for path in (unlearned_path, other_path)
        for g in range(GROUPS)
    ]
    save(OUT / "rating" / dataset / "tuned" / setting / f"s{split:03d}.npz", **_ratings(dataset, split, models))


TASKS = {
    f.__name__: f
    for f in (
        search,
        search_direction,
        search_current,
        tuned,
        central_average,
        rating_tuned,
        train,
        train_two,
        rating_two,
        attack,
        unlearn,
        unlearn_other,
        leak,
        rating,
        rating_unlearned,
        rating_other,
        rating_original,
        link,
        link_control,
        link_dose,
        current,
        current_control,
        central,
        central_rounds,
    )
}


def case(script: str, *args) -> None:
    """A published evaluation or model, in a process of its own because the authors' modules share names."""
    import subprocess
    import sys

    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(SRC), os.environ.get("PYTHONPATH", "")])}
    run = subprocess.run(
        [sys.executable, "-m", f"blindbydesign.published.{script}", *map(str, args)],
        capture_output=True,
        text=True,
        env=env,
    )
    if run.returncode:
        raise RuntimeError(run.stderr[-3000:])


TASKS["case"] = case
