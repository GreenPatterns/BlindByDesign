"""Six unlearning methods for one request: delete a group of audited users from the model trained on everybody.

No method trains on a client's last snapshot, so edges of that snapshot stay a valid never-trained control.
All of them read the input of the last training step (snapshots 0..S-2 of every client). The retained edges
are read on the graph and the features without the users, the deleted ones on the original input. If the model
was trained without other users, their edges are absent from everything that a method reads.
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from blindbydesign import config
from blindbydesign.core.world import World
from blindbydesign.models.fast_trainer import Backbone, edge_weights, label_maps, make_shot, operate, spectral

_D = config.load("unlearning")["defaults"]
EPOCHS, LR, WEIGHT_DECAY, CLIP = _D["epochs"], _D["learning_rate"], _D["weight_decay"], _D["clip_norm"]
DELETE_EPOCHS, DELETE_LR, DELETE_ALPHA, DELETE_PAIRS = (
    _D["gnndelete"][k] for k in ("epochs", "learning_rate", "deletion_weight", "pairs")
)
STEPS = _D["influence"]["iterations"]  # of the inverse-Hessian recursion of GIF


@dataclass
class Part:
    """One client: its graph, and the edges whose logits are read."""

    rows: np.ndarray
    nodes: torch.Tensor
    place: list
    shots: list
    src: torch.Tensor
    dst: torch.Tensor
    y: torch.Tensor


class View:
    """Snapshots 0..S-2 (or all S with `last`) of every client on the kept edges."""

    def __init__(
        self, w: World, keep: np.ndarray, features: torch.Tensor, trust: np.ndarray | None = None, last: bool = False
    ) -> None:
        self.features, self.parts = features, []
        trust, pairs = w.trust if trust is None else trust, np.column_stack([w.src, w.dst])
        for rows in w.graph(keep).values():
            rows = rows if last else rows[:-1]
            every = np.concatenate(rows)
            shots, nodes = [make_shot(pairs[r], trust[r]) for r in rows], np.unique(pairs[every])
            place = [torch.from_numpy(np.searchsorted(nodes, s.nodes.numpy())) for s in shots]
            ends = [torch.from_numpy(np.searchsorted(nodes, pairs[every, k])) for k in (0, 1)]
            self.parts.append(Part(every, torch.from_numpy(nodes), place, shots, *ends, torch.from_numpy(trust[every])))

    def embed(self, b: Backbone, p: dict, part: Part) -> torch.Tensor:
        return b.embed(p, self.features, part.nodes, part.place, part.shots)

    def logits(self, b: Backbone, p: dict, part: Part) -> torch.Tensor:
        """(edges, 2): the head's output, columns distrust and trust."""
        return pair_logits(p, self.embed(b, p, part), part.src, part.dst)


def pair_logits(p: dict, z: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    w = p["regression_weights"]
    half = len(w) // 2
    return (z @ w[:half])[src] + (z @ w[half:])[dst]


@dataclass
class Request:
    w: World
    b: Backbone
    base: torch.Tensor
    users: np.ndarray
    present: np.ndarray  # edges the provider holds before the request
    keep: np.ndarray  # edges that remain
    before: View  # original input
    after: View  # input without the users
    seed: int


def balanced_loss(logits: torch.Tensor, y: torch.Tensor) -> float:
    """Cross-entropy with equal weight on both classes."""
    loss = F.cross_entropy(logits, y, reduction="none")
    return float(np.mean([float(loss[y == c].mean()) for c in (0, 1) if (y == c).any()]))


def class_weighted(r: Request, view: View, p: dict) -> torch.Tensor:
    """The training loss of the last local step, averaged over the clients."""
    total = 0.0
    for part in view.parts:
        weight = torch.from_numpy(edge_weights(part.y.numpy(), np.ones(len(part.rows)), True)).float()
        total = total + (F.cross_entropy(view.logits(r.b, p, part), part.y, reduction="none") * weight).sum()
    return total / len(view.parts)


def descend(
    r: Request,
    objective: Callable[[dict], torch.Tensor],
    clip: bool = False,
    stop: Callable[[dict], bool] | None = None,
    lr: float = LR,
    epochs: int = EPOCHS,
) -> tuple[torch.Tensor, int]:
    theta = r.base.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([theta], lr=lr, weight_decay=WEIGHT_DECAY)
    for epoch in range(epochs):
        optimizer.zero_grad()
        objective(r.b.named(theta)).backward()
        if clip:
            torch.nn.utils.clip_grad_norm_([theta], CLIP)
        optimizer.step()
        if stop is not None and stop(r.b.named(theta.detach())):
            return theta.detach(), epoch + 1
    return theta.detach(), epochs


def finetune(r: Request, lr: float = LR, epochs: int = EPOCHS) -> dict:
    """Fine-tuning: the training loss on the remaining edges."""
    flat, _ = descend(r, lambda p: class_weighted(r, r.after, p), lr=lr, epochs=epochs)
    return {"flat": flat}


def flip(r: Request, lr: float = LR, epochs: int = EPOCHS) -> dict:
    """Label flipping: fine-tuning with trust and distrust exchanged on the deleted edges, in the input and in the loss."""
    trust = np.where(r.keep, r.w.trust, 1 - r.w.trust)
    view = View(r.w, r.present, r.before.features, trust)
    flat, _ = descend(r, lambda p: class_weighted(r, view, p), lr=lr, epochs=epochs)
    return {"flat": flat}


def ascent(r: Request, lr: float = LR, epochs: int = EPOCHS, share: float = 1.0, look_first: bool = True) -> dict:
    """Gradient ascent on the label loss of the deleted edges, descent on the remaining ones.

    It stops at the first epoch at which the deleted edges are fitted no better than the remaining edges of
    the clients' last snapshots, which no model trained on. Those edges are only read. `share` is the weight of the
    ascent. Without `look_first`, the rule is checked after every step only, so the method never releases the original model.
    """
    held_out = View(r.w, r.keep, r.after.features, last=True)

    def deleted_loss(p: dict) -> tuple[torch.Tensor, torch.Tensor]:
        pieces = []
        for part in r.before.parts:
            gone = torch.from_numpy(~r.keep[part.rows])
            pieces.append((r.before.logits(r.b, p, part)[gone], part.y[gone]))
        return torch.cat([a for a, _ in pieces]), torch.cat([y for _, y in pieces])

    def objective(p: dict) -> torch.Tensor:
        logits, y = deleted_loss(p)
        weight = torch.from_numpy(edge_weights(y.numpy(), np.ones(len(y)), True)).float()
        return class_weighted(r, r.after, p) - share * (F.cross_entropy(logits, y, reduction="none") * weight).sum()

    @torch.no_grad()
    def stop(p: dict) -> bool:
        pieces = []
        for part in held_out.parts:
            last = torch.from_numpy(~r.w.trained[part.rows])
            pieces.append((held_out.logits(r.b, p, part)[last], part.y[last]))
        reference = balanced_loss(torch.cat([a for a, _ in pieces]), torch.cat([y for _, y in pieces]))
        return balanced_loss(*deleted_loss(p)) >= reference

    if look_first and stop(r.b.named(r.base)):
        return {"flat": r.base.clone(), "epochs": 0}
    flat, taken = descend(r, objective, clip=True, stop=stop, lr=lr, epochs=epochs)
    return {"flat": flat, "epochs": taken}


def push(r: Request) -> dict:
    """The paper's earlier bounded objective: loss on the remaining edges minus the squared distance to 1/2 on the deleted ones."""

    def objective(p: dict) -> torch.Tensor:
        kept, away, n_kept, n_away = 0.0, 0.0, 0, 0
        for part in r.before.parts:
            stay, logits = torch.from_numpy(r.keep[part.rows]), r.before.logits(r.b, p, part)
            kept, n_kept = kept + F.cross_entropy(logits[stay], part.y[stay], reduction="sum"), n_kept + int(stay.sum())
            away, n_away = away + ((logits[~stay].softmax(1) - 0.5) ** 2).mean(1).sum(), n_away + int((~stay).sum())
        return kept / n_kept - away / n_away

    flat, _ = descend(r, objective, clip=True)
    return {"flat": flat}


def layer_states(r: Request, p: dict, shot) -> list[torch.Tensor]:
    """The state of every node of a snapshot after each structural layer and its deletion operator."""
    h, out = spectral(p, "structural_layer.initial_node_mapper", r.after.features[shot.nodes]), []
    for i, g in enumerate(label_maps(p, r.b.n_layers)):
        name = f"structural_layer.conv_layers.{i}"
        new = F.relu(
            F.linear(
                torch.cat([shot.out_mean @ h, shot.out_label @ g, shot.in_mean @ h, shot.in_label @ g], 1),
                p[f"{name}.weight"],
                p[f"{name}.bias"],
            )
        )
        h = operate(p, i, new + h if new.shape == h.shape else new, shot.nodes)
        out.append(h)
    return out


def state_terms(
    r: Request, p0: dict, masks: list[torch.Tensor], rng: np.random.Generator
) -> list[Callable[[dict, float], torch.Tensor]]:
    """The loss of the authors' code: node states after every layer, in place of the predictions for edges.

    The endpoints of deleted edges are drawn towards the original states of random nodes, which are drawn once. The other
    nodes that an operator changes are held at their original states. One term per client and snapshot.
    """
    w, pairs, terms = r.w, np.column_stack([r.w.src, r.w.dst]), []
    for old, rows in w.graph(r.present).items():
        for every in rows[:-1]:
            stay, lost = every[r.keep[every]], every[~r.keep[every]]
            shot = make_shot(pairs[stay], w.trust[stay], nodes=np.unique(pairs[every]))
            with torch.no_grad():
                before = layer_states(r, p0, shot)
            ends = torch.from_numpy(np.searchsorted(shot.nodes.numpy(), pairs[lost].T.ravel()))
            drawn = torch.from_numpy(rng.integers(len(shot.nodes), size=len(ends)))
            still = torch.ones(len(shot.nodes), dtype=torch.bool)
            still[ends] = False

            def term(
                p: dict, alpha: float, shot=shot, before=before, ends=ends, drawn=drawn, still=still
            ) -> torch.Tensor:
                total = torch.zeros(())
                for z, z0, mask in zip(layer_states(r, p, shot), before, masks):
                    hold = still & mask[shot.nodes]
                    if len(ends):
                        total = total + alpha * F.mse_loss(z[ends], z0[drawn])
                    if hold.any():
                        total = total + (1 - alpha) * F.mse_loss(z[hold], z0[hold])
                return total

            terms.append(term)
    return terms


def gnndelete(
    r: Request,
    lr: float = DELETE_LR,
    alpha: float = DELETE_ALPHA,
    epochs: int = DELETE_EPOCHS,
    identity: bool = False,
    states: bool = False,
) -> dict:
    """GNNDelete (Cheng et al., ICLR 2023): frozen weights and one trained deletion operator after each layer.

    The operator after layer l replaces the state of the nodes within l hops of a deleted edge. The loss is the mean
    of two squared errors: deleted edges against random pairs (logits), and remaining edges within two hops against
    the original model (probabilities). As in the authors' code: start ones/1000, Adam 1e-3. The operators with the
    lowest training loss in 300 epochs are kept. `identity` starts the operators at the identity, a line that is commented
    out in the authors' code. `states` uses the loss of their code, which compares node states after every layer.
    """
    w, b, rng = r.w, r.b, np.random.default_rng(r.seed)
    held = r.present & w.trained
    gone, reach, masks = held & ~r.keep, np.zeros(w.n, bool), []
    reach[np.r_[w.src[gone], w.dst[gone]]] = True
    for _ in range(b.n_layers):
        step = held & (reach[w.src] | reach[w.dst])
        reach = reach.copy()
        reach[np.r_[w.src[step], w.dst[step]]] = True
        masks.append(torch.from_numpy(reach))
    near, p0 = masks[1].numpy(), b.named(r.base)
    work = []
    for part, old in zip(r.after.parts, r.before.parts):
        lost = old.rows[~r.keep[old.rows]]
        nodes = torch.from_numpy(
            np.union1d(part.nodes.numpy(), np.r_[w.src[lost], w.dst[lost]])
        )  # the users are isolated now
        place = [torch.searchsorted(nodes, s.nodes) for s in part.shots]
        inside = part.rows[near[w.src[part.rows]] & near[w.dst[part.rows]]]
        if len(inside) > DELETE_PAIRS:
            inside = rng.choice(inside, DELETE_PAIRS, replace=False)
        ends = [
            torch.searchsorted(nodes, torch.from_numpy(e))
            for e in (w.src[inside], w.dst[inside], w.src[lost], w.dst[lost])
        ]
        with torch.no_grad():
            z = b.embed(p0, r.after.features, nodes, place, part.shots)
            target = pair_logits(p0, z, ends[0], ends[1]).softmax(1)
        work.append((nodes, place, part.shots, ends, target))
    widths = [p0[f"structural_layer.conv_layers.{i}.weight"].shape[0] for i in range(b.n_layers)]
    operators = [
        torch.eye(d).requires_grad_(True) if identity else torch.full((d, d), 1e-3, requires_grad=True) for d in widths
    ]
    optimizer = torch.optim.Adam(operators, lr=lr)
    terms = state_terms(r, p0, masks, rng) if states else []
    p, best, kept, history = {**p0, "operators": list(zip(masks, operators))}, np.inf, None, []
    for _ in range(epochs):
        optimizer.zero_grad()
        total = 0.0
        for term in terms:
            loss = term(p, alpha)
            loss.backward()
            total += float(loss.detach()) / len(terms)
        for nodes, place, shots, (rs, rd, ds, dd), target in () if states else work:
            z = b.embed(p, r.after.features, nodes, place, shots)
            loss = torch.zeros(())
            if len(ds):
                a, c = (torch.from_numpy(rng.integers(len(nodes), size=len(ds))) for _ in range(2))
                loss = loss + alpha * F.mse_loss(pair_logits(p, z, ds, dd), pair_logits(p, z, a, c))
            if len(rs):
                loss = loss + (1 - alpha) * F.mse_loss(pair_logits(p, z, rs, rd).softmax(1), target)
            if not loss.requires_grad:
                continue
            loss.backward()
            total += float(loss.detach()) / len(work)
        history.append(total)
        if total < best:
            best, kept = total, [o.detach().clone() for o in operators]
        optimizer.step()
    return {
        "flat": r.base.clone(),
        "masks": np.stack([m.numpy() for m in masks]),
        "history": np.array(history, np.float32),
        **{f"operator{i}": o.numpy() for i, o in enumerate(kept)},
    }


def influence(r: Request, steps: int = STEPS) -> dict:
    """GIF (Wu et al., WWW 2023): one influence-function update that also accounts for the changed neighborhoods.

    v is the gradient of the loss on the original input minus the gradient on the remaining edges and input, with the
    same weight per edge. The authors' recursion h <- v + h - H h / scale runs `steps` times, 100 by default. H is the Gauss-Newton matrix,
    because the exact Hessian has negative eigenvalues here and the recursion would diverge. The scale is 1.1 times
    its largest eigenvalue (power iteration).
    """
    theta = r.base.clone().requires_grad_(True)
    p, n = r.b.named(theta), len(r.before.parts)
    graphs, v = [], torch.zeros_like(r.base)
    for part, rest in zip(r.before.parts, r.after.parts):
        weight = np.zeros(len(r.w.src))
        weight[part.rows] = edge_weights(part.y.numpy(), np.ones(len(part.rows)), True) / n
        all_w, rest_w = (torch.from_numpy(weight[q.rows]).float() for q in (part, rest))
        out = r.before.logits(r.b, p, part)
        margin = out[:, 1] - out[:, 0]
        v += torch.autograd.grad(
            (F.cross_entropy(out, part.y, reduction="none") * all_w).sum(), theta, retain_graph=True
        )[0]
        v -= torch.autograd.grad(
            (F.cross_entropy(r.after.logits(r.b, p, rest), rest.y, reduction="none") * rest_w).sum(), theta
        )[0]
        dummy = torch.zeros_like(margin, requires_grad=True)
        (pulled,) = torch.autograd.grad(
            margin, theta, dummy, create_graph=True
        )  # linear in dummy: gives J x by one more backward pass
        curvature = (all_w * margin.sigmoid() * (1 - margin.sigmoid())).detach()
        graphs.append((margin, dummy, pulled, curvature))

    def times_h(x: torch.Tensor) -> torch.Tensor:
        total = torch.zeros_like(x)
        for margin, dummy, pulled, curvature in graphs:
            (along,) = torch.autograd.grad(pulled, dummy, x, retain_graph=True)
            total += torch.autograd.grad(margin, theta, curvature * along, retain_graph=True)[0]
        return total

    x, top = torch.from_numpy(np.random.default_rng(r.seed).normal(size=len(v))).float(), 0.0
    for _ in range(12):
        x = times_h(x / x.norm())
        top = float(x.norm())
    scale, h = 1.1 * top, v.clone()
    for _ in range(steps):
        h = v + h - times_h(h) / scale
    change = h / scale
    return {"flat": r.base + change, "scale": scale, "moved": float(change.norm()), "gradient": float(v.norm())}


# every method by name: Request -> {"flat": the new weights, ...}
METHODS = {f.__name__: f for f in (finetune, flip, ascent, push, gnndelete, influence)}


def register(method: Callable[[Request], dict]) -> Callable[[Request], dict]:
    """Add a method of your own, as a decorator. docs/EXTENDING.md has an example."""
    METHODS[method.__name__] = method
    return method


def _load_plugin(path: str) -> None:
    """Run a Python file that registers methods. scripts/rate_method.py names it in BBD_PLUGIN, so that every worker loads it."""
    spec = importlib.util.spec_from_file_location("bbd_plugin", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


# setting name -> (method, options); docs/PLAN.md fixed them before any of them was rated
SETTINGS: dict[str, tuple[str, dict]] = {
    name: (method, options) for name, (method, options) in config.load("unlearning")["settings"].items()
}


def request(
    w: World,
    b: Backbone,
    base: torch.Tensor,
    users: np.ndarray,
    feature_seed: int,
    seed: int,
    absent: np.ndarray | None = None,
) -> Request:
    """Delete `users` from `base`; `absent` are users whose edges `base` never saw."""
    present = w.without(w.users[:0] if absent is None else absent)
    keep = present & w.without(users)
    before, after = (View(w, mask, w.features(mask, feature_seed)) for mask in (present, keep))
    return Request(w, b, base, users, present, keep, before, after, seed)


if os.environ.get("BBD_PLUGIN"):
    _load_plugin(os.environ["BBD_PLUGIN"])
