"""Fast trainer of the released backbone, equal to the project's trainer up to rounding.

The project's loop embeds every node at every step, computes every time step of the temporal layer
and evaluates after each step for logging. The loss reads the last time step of the nodes that
occur in a training edge, so this module computes only that. The arithmetic, the optimizer, the
order of the steps and the aggregation are those of trustmodel/basic_client.py and basic_server.py;
tests/known_answers/check_round.py compares a whole round with the original in double precision.

Every parameter lives in one flat vector, which makes FedAvg a mean and Adam one update.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

LOG_MIN = math.log(1e-6)  # s3r.py clamps the state decay to [1e-6, 1] before it takes the logarithm


@dataclass
class Shot:
    """One snapshot on its own active nodes. Means over an empty neighborhood are zero, as in scatter_mean."""

    nodes: torch.Tensor  # global ids, sorted
    out_mean: torch.Tensor  # sparse, row-normalized: mean over the targets of a node's out-edges
    in_mean: torch.Tensor  # sparse, row-normalized: mean over the sources of a node's in-edges
    out_label: torch.Tensor  # (nodes, 2) share of trust and distrust among the out-edges
    in_label: torch.Tensor  # the same for the in-edges


@dataclass
class Step:
    """Input of one training step: snapshots 0..t-1 of one client."""

    nodes: torch.Tensor  # global ids of the nodes that occur in these snapshots
    place: list[torch.Tensor]  # row of every node of snapshot i within `nodes`
    src: torch.Tensor
    dst: torch.Tensor
    y: torch.Tensor  # 1 trust, 0 distrust
    weight: torch.Tensor  # per edge: how often it counts, times the weight of its class; sums to one


def _row_mean(rows: np.ndarray, cols: np.ndarray, n: int, dtype: torch.dtype) -> torch.Tensor:
    m = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    m.sum_duplicates()
    degree = np.maximum(np.asarray(m.sum(1)).ravel(), 1)
    m = sp.diags(1 / degree) @ m
    m = m.tocsr()
    return torch.sparse_csr_tensor(
        torch.from_numpy(m.indptr.astype(np.int64)),
        torch.from_numpy(m.indices.astype(np.int64)),
        torch.from_numpy(m.data).to(dtype),
        size=(n, n),
    )


def make_shot(
    edges: np.ndarray, trust: np.ndarray, dtype: torch.dtype = torch.float32, nodes: np.ndarray | None = None
) -> Shot:
    """`nodes` may add nodes without an edge; by default the snapshot holds the endpoints of its edges."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    trust = np.asarray(trust, dtype=np.float64)
    nodes = np.unique(edges) if nodes is None else nodes
    src, dst, n = np.searchsorted(nodes, edges[:, 0]), np.searchsorted(nodes, edges[:, 1]), len(nodes)

    def label_share(index: np.ndarray) -> torch.Tensor:
        count = np.stack([np.bincount(index, trust, n), np.bincount(index, 1 - trust, n)], 1)
        return torch.from_numpy(count / np.maximum(count.sum(1, keepdims=True), 1)).to(dtype)

    return Shot(
        torch.from_numpy(nodes),
        _row_mean(src, dst, n, dtype),
        _row_mean(dst, src, n, dtype),
        label_share(src),
        label_share(dst),
    )


def edge_weights(y: np.ndarray, count: np.ndarray, class_weights: bool) -> np.ndarray:
    """Normalized weights of the project's class-weighted mean; `count` is how often an edge enters the loss."""
    per_class = np.bincount(y, count, 2)
    w = count * (count.sum() / np.maximum(per_class, 1))[y] if class_weights else count
    return w / w.sum()


def make_step(
    edges: list[np.ndarray],
    trust: list[np.ndarray],
    count: list[np.ndarray],
    shots: list[Shot],
    t: int,
    class_weights: bool = True,
    dtype: torch.dtype = torch.float32,
) -> Step:
    e, y, c = np.concatenate(edges[:t]), np.concatenate(trust[:t]), np.concatenate(count[:t])
    nodes = np.unique(e)
    place = [torch.from_numpy(np.searchsorted(nodes, s.nodes.numpy())) for s in shots[:t]]
    w = edge_weights(y, c, class_weights)
    e, y, w = e[c > 0], y[c > 0], w[c > 0]
    return Step(
        torch.from_numpy(nodes),
        place,
        torch.from_numpy(np.searchsorted(nodes, e[:, 0])),
        torch.from_numpy(np.searchsorted(nodes, e[:, 1])),
        torch.from_numpy(y),
        torch.from_numpy(w).to(dtype),
    )


# -- the model as a function of named tensors --------------------------------------------------------


def spectral(p: dict, name: str, x: torch.Tensor) -> torch.Tensor:
    proj = x @ p[f"{name}.W"] + p[f"{name}.b"]
    rff = torch.cat([torch.cos(proj), torch.sin(proj)], -1)
    gated = F.linear(rff, p[f"{name}.W_value.weight"]) * F.silu(F.linear(rff, p[f"{name}.W_gate.weight"]))
    return F.linear(gated, p[f"{name}.head.weight"], p[f"{name}.head.bias"])


def label_maps(p: dict, n_layers: int) -> list[torch.Tensor]:
    """Per layer, the mapped trust label and the mapped distrust label."""
    eye = torch.eye(2, dtype=p["regression_weights"].dtype)
    return [spectral(p, f"structural_layer.conv_layers.{i}.transformation_gaussian", eye) for i in range(n_layers)]


def operate(p: dict, i: int, h: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
    """GNNDelete's operator after layer i: it replaces the state of the nodes it acts on. No-op for other models."""
    if "operators" not in p:
        return h
    mask, w = p["operators"][i]
    return torch.where(mask[nodes].unsqueeze(1), h @ w, h)


def structure(p: dict, h: torch.Tensor, shot: Shot, labels: list[torch.Tensor]) -> torch.Tensor:
    for i, g in enumerate(labels):
        name = f"structural_layer.conv_layers.{i}"
        joined = torch.cat([shot.out_mean @ h, shot.out_label @ g, shot.in_mean @ h, shot.in_label @ g], 1)
        new = F.relu(F.linear(joined, p[f"{name}.weight"], p[f"{name}.bias"]))
        h = operate(p, i, new + h if new.shape == h.shape else new, shot.nodes)
    return h


def temporal_last(
    p: dict, x: torch.Tensor, pattern: torch.Tensor, d_state: int, d_conv: int, top_k_ratio: float
) -> torch.Tensor:
    """The last time step of S3R.forward for sequences x (nodes, steps, width)."""
    t = "SSM_attention_temporal_layer."
    n, length, width = x.shape
    heads = pattern.shape[0]
    h = x + p[t + "position_embeddings"][:length]

    # selective state space block, all time steps (they bias the attention keys)
    u, z = (h @ p[t + "ssm_block.W_in"]).chunk(2, -1)
    kernel = min(d_conv, length)
    weight = p[t + "ssm_block.conv1d.weight"][:, 0, :kernel]  # (inner, kernel)
    conv = 0
    for k in range(kernel):  # causal convolution: position s reads s - (kernel - 1 - k)
        lag = kernel - 1 - k
        piece = u if lag == 0 else F.pad(u[:, : length - lag], (0, 0, lag, 0))
        conv = conv + piece * weight[:, k]
    u = F.silu(conv)
    rank = p[t + "ssm_block.W_dt"].shape[0]
    delta_r, b, c = torch.split(u @ p[t + "ssm_block.W_x"], [rank, d_state, d_state], -1)
    delta = F.softplus(delta_r @ p[t + "ssm_block.W_dt"] + p[t + "ssm_block.b_dt"]).clamp(1e-5, 10.0)
    a = -torch.exp(p[t + "ssm_block.A_log"])
    drive = delta * u
    state, ys = None, []
    for s in range(length):
        push = drive[:, s].unsqueeze(-1) * b[:, s].unsqueeze(1)
        state = push if state is None else torch.exp((delta[:, s].unsqueeze(-1) * a).clamp(LOG_MIN, 0.0)) * state + push
        ys.append(torch.bmm(state, c[:, s].unsqueeze(-1)).squeeze(-1))
    y = torch.stack(ys, 1)
    context = (y * F.silu(z) + u * p[t + "ssm_block.D"]) @ p[t + "ssm_block.W_out"]

    # sparse attention, last query only
    last = h[:, -1]
    q = (last @ p[t + "W_q"]).view(n, heads, 1, -1)
    key = (h @ p[t + "W_k"]).view(n, length, heads, -1).transpose(1, 2)
    value = (h @ p[t + "W_v"]).view(n, length, heads, -1).transpose(1, 2)
    scores = (q @ key.transpose(-2, -1)).squeeze(2) * p[t + "attention_temp"].view(1, heads, 1)
    scores = scores + (context @ p[t + "W_ssm_bias"]).transpose(1, 2)
    chosen = torch.zeros_like(scores, dtype=torch.bool)
    chosen.scatter_(-1, torch.topk(scores, max(1, int(length * top_k_ratio)), -1)[1], True)
    chosen[:, :, 0] = True
    mask = pattern[:, length - 1, :length].unsqueeze(0) | chosen
    attended = (F.softmax(scores.masked_fill(~mask, float("-inf")), -1).unsqueeze(2) @ value).reshape(n, width)
    last = last + (attended @ p[t + "W_o"]) * p[t + "attention_gain"][0, 0]
    val, gate = (last @ p[t + "W_gate"]).chunk(2, -1)
    return last + val * torch.sigmoid(gate) * p[t + "ffn_gain"][0, 0]


class Backbone:
    """The released backbone with its parameters in one flat vector."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.names = [k for k, _ in model.named_parameters()]
        self.shapes = [v.shape for _, v in model.named_parameters()]
        self.sizes = [v.numel() for _, v in model.named_parameters()]
        temporal = model.SSM_attention_temporal_layer
        self.pattern = temporal.sparse_pattern
        self.sizes_in_time = {
            "d_state": temporal.ssm_block.d_state,
            "d_conv": temporal.ssm_block.d_conv,
            "top_k_ratio": temporal.top_k_ratio,
        }
        self.n_layers = len(model.structural_layer.conv_layers)
        if model.structural_layer.projection is not None or model.dropout:
            raise NotImplementedError("the released configuration has no input projection and no dropout")

    def flatten(self, state: dict) -> torch.Tensor:
        return torch.cat([state[k].reshape(-1) for k in self.names]).clone()

    def named(self, flat: torch.Tensor) -> dict[str, torch.Tensor]:
        return {k: v.view(s) for k, v, s in zip(self.names, flat.split(self.sizes), self.shapes)}

    def sequence(
        self, p: dict, features: torch.Tensor, nodes: torch.Tensor, place: list[torch.Tensor], shots: list[Shot]
    ) -> torch.Tensor:
        """Structural output (nodes, snapshots, width). Nodes absent from a snapshot look isolated there."""
        h0, labels = spectral(p, "structural_layer.initial_node_mapper", features[nodes]), label_maps(p, self.n_layers)
        isolated, columns = self.isolated(p, nodes), []
        for at, shot in zip(place, shots):  # index_put keeps the gradient of both parts
            columns.append(isolated.index_put((at,), structure(p, h0[at], shot, labels)))
        return torch.stack(columns, 1)

    def isolated(self, p: dict, nodes: torch.Tensor) -> torch.Tensor:
        """Structural output of nodes without an edge. The last layer has no self term, so it is the bias."""
        last = self.n_layers - 1
        return operate(p, last, F.relu(p[f"structural_layer.conv_layers.{last}.bias"]).expand(len(nodes), -1), nodes)

    def final(self, p: dict, sequence: torch.Tensor, chunk: int = 512) -> torch.Tensor:
        return torch.cat([temporal_last(p, part, self.pattern, **self.sizes_in_time) for part in sequence.split(chunk)])

    def embed(
        self, p: dict, features: torch.Tensor, nodes: torch.Tensor, place: list[torch.Tensor], shots: list[Shot]
    ) -> torch.Tensor:
        """Final embedding of `nodes` from the given snapshots."""
        return self.final(p, self.sequence(p, features, nodes, place, shots))

    def loss(self, p: dict, features: torch.Tensor, step: Step, shots: list[Shot]) -> torch.Tensor:
        z = self.embed(p, features, step.nodes, step.place, shots)
        w = p["regression_weights"]
        half = w.shape[0] // 2
        logits = (z @ w[:half])[step.src] + (z @ w[half:])[step.dst]
        return (F.cross_entropy(logits, step.y, reduction="none") * step.weight).sum()


@dataclass
class ClientData:
    shots: list[Shot]
    steps: list[Step]


def prepare(
    world,
    keep: np.ndarray,
    count: np.ndarray | None = None,
    class_weights: bool = True,
    dtype: torch.dtype = torch.float32,
) -> list[ClientData]:
    """Training input of every client on the kept edges; `count` says how often an edge enters the loss."""
    out = []
    count = np.ones(len(world.src)) if count is None else count
    pairs = np.column_stack([world.src, world.dst])
    for rows in world.graph(keep).values():
        edges, trust, counts = [pairs[r] for r in rows], [world.trust[r] for r in rows], [count[r] for r in rows]
        shots = [make_shot(e, y, dtype) for e, y in zip(edges, trust)]
        out.append(
            ClientData(
                shots, [make_step(edges, trust, counts, shots, t, class_weights, dtype) for t in range(2, len(rows))]
            )
        )
    return out


def adam_steps(
    flat: torch.Tensor, losses: list[Callable[[torch.Tensor], torch.Tensor]], lr: float, weight_decay: float
) -> torch.Tensor:
    """One fresh Adam optimizer over the given sequence of losses."""
    theta = flat.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([theta], lr=lr, weight_decay=weight_decay)
    for loss in losses:
        optimizer.zero_grad()
        loss(theta).backward()
        optimizer.step()
    return theta.detach()


def train(
    backbone: Backbone,
    start: torch.Tensor,
    features: torch.Tensor,
    clients: list[ClientData],
    rounds: int,
    epochs: int = 2,
    lr: float = 5e-3,
    weight_decay: float = 1e-5,
) -> torch.Tensor:
    """Federated training: every round, each client starts from the average and takes its steps in time order."""
    flat = start
    for _ in range(rounds):
        local = []
        for data in clients:
            losses = [
                lambda theta, s=step, d=data: backbone.loss(backbone.named(theta), features, s, d.shots)
                for step in data.steps
                for _ in range(epochs)
            ]
            local.append(adam_steps(flat, losses, lr, weight_decay))
        flat = torch.stack(local, -1).mean(-1)
    return flat
