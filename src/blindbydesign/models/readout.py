"""What an auditor or an adversary reads from a model: the fit of known edges and the logit of planted ones."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from blindbydesign.models.fast_trainer import Backbone, label_maps, make_shot, operate, spectral


class EdgeReader:
    """Trust logit of every edge of a graph under a model, for two views of the edge's client.

    View 0 stops before the client's last snapshot, as the last training step does. View 1 includes it.
    """

    def __init__(self, world, keep: np.ndarray | None = None, dtype: torch.dtype = torch.float32) -> None:
        keep = np.ones(len(world.src), bool) if keep is None else keep
        pairs, self.parts, self.n = np.column_stack([world.src, world.dst]), [], len(world.src)
        for rows in world.graph(keep).values():
            shots, every = [make_shot(pairs[r], world.trust[r], dtype) for r in rows], np.concatenate(rows)
            nodes = np.unique(pairs[every])
            place = [torch.from_numpy(np.searchsorted(nodes, s.nodes.numpy())) for s in shots]
            ends = [torch.from_numpy(np.searchsorted(nodes, pairs[every, k])) for k in (0, 1)]
            self.parts.append((every, torch.from_numpy(nodes), place, shots, *ends))

    @torch.no_grad()
    def __call__(self, b: Backbone, p: dict, features: torch.Tensor) -> np.ndarray:
        out = np.full((2, self.n), np.nan, dtype=np.float64)
        head = p["regression_weights"][:, 1] - p["regression_weights"][:, 0]
        half = len(head) // 2
        for rows, nodes, place, shots, s, d in self.parts:
            sequence = b.sequence(p, features, nodes, place, shots)
            for view, length in enumerate((len(shots) - 1, len(shots))):
                z = b.final(p, sequence[:, :length])
                out[view, rows] = ((z @ head[:half])[s] + (z @ head[half:])[d]).numpy()
        return out


@dataclass
class Site:
    """Candidates planted in one snapshot, with every node whose state the planted edge can change."""

    shot: int  # snapshot number within the client
    at: np.ndarray  # candidate numbers
    v: torch.Tensor  # local row of every candidate
    u: int  # local row of the user
    degree: tuple  # out- and in-degree of all local rows
    owner: torch.Tensor  # per pair, position in `at`
    x: torch.Tensor  # per pair, local row of a neighbor of the user or of the candidate
    ids: tuple  # global ids of the user (repeated), the candidates and the pairs' neighbors
    n: tuple  # per pair, number of edges x->u, u->x, x->v, v->x


class Planter:
    """Trust logit of one planted edge user -> v per candidate v, without embedding the graph again.

    Planting changes the user and v in layer 1, their neighbors in layer 2, and through them the user and v
    in layer 3; the read-out needs those two only. The user may keep edges (an adversary who knows some of
    them puts them back), but no candidate may be a neighbor of the user in the given graph.
    """

    def __init__(
        self,
        world,
        keep: np.ndarray,
        user: int,
        candidates: np.ndarray,
        sites: np.ndarray,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """`sites` holds client and snapshot per candidate."""
        pairs, self.user, self.candidates, self.parts = (
            np.column_stack([world.src, world.dst]),
            user,
            np.asarray(candidates),
            [],
        )
        for client, rows in world.graph(keep).items():
            mine = np.flatnonzero(sites[:, 0] == client)
            if not len(mine):
                continue
            nodes = np.unique(np.concatenate([pairs[np.concatenate(rows)].ravel(), self.candidates[mine], [user]]))
            shots = [make_shot(pairs[r], world.trust[r], dtype) for r in rows]
            place = [torch.from_numpy(np.searchsorted(nodes, s.nodes.numpy())) for s in shots]
            here = []
            for t in np.unique(sites[mine, 1]):  # these snapshots get rows for the user and for the candidates
                at = mine[sites[mine, 1] == t]
                shots[t], site = self._site(pairs[rows[t]], world.trust[rows[t]], int(t), at, dtype)
                place[t] = torch.from_numpy(np.searchsorted(nodes, shots[t].nodes.numpy()))
                here.append(site)
            at = np.concatenate([s.at for s in here])
            self.parts.append(
                (
                    torch.from_numpy(nodes),
                    place,
                    shots,
                    here,
                    at,
                    torch.from_numpy(np.searchsorted(nodes, self.candidates[at])),
                    int(np.searchsorted(nodes, user)),
                    torch.from_numpy(np.concatenate([np.full(len(s.at), s.shot) for s in here])),
                )
            )

    def _site(self, edges: np.ndarray, trust: np.ndarray, t: int, at: np.ndarray, dtype: torch.dtype):
        nodes = np.unique(np.concatenate([edges.ravel(), self.candidates[at], [self.user]]))
        m = len(nodes)
        shot = make_shot(edges, trust, dtype, nodes)
        s, d = np.searchsorted(nodes, edges[:, 0]), np.searchsorted(nodes, edges[:, 1])
        out = sp.csr_matrix((np.ones(len(s)), (s, d)), shape=(m, m))  # out[x, y] = number of edges x -> y
        out.sum_duplicates()
        into = out.T.tocsr()
        v, u = np.searchsorted(nodes, self.candidates[at]), int(np.searchsorted(nodes, self.user))
        near_u = np.union1d(out[u].indices, into[u].indices)
        if np.isin(v, near_u).any() or (v == u).any():
            raise ValueError("a candidate is the user or a neighbor of the user")
        own_out, own_in = out[v].tocoo(), into[v].tocoo()
        keys = np.unique(
            np.concatenate(
                [
                    own_out.row.astype(np.int64) * m + own_out.col,
                    own_in.row.astype(np.int64) * m + own_in.col,
                    (np.arange(len(v))[:, None] * m + near_u).ravel(),
                ]
            )
        )
        owner, x = keys // m, keys % m
        look = lambda matrix, a, c: np.asarray(matrix[a, c]).ravel() if len(a) else np.zeros(0)
        counts = [
            look(into, np.full(len(x), u), x),
            look(out, np.full(len(x), u), x),
            look(into, v[owner], x),
            look(out, v[owner], x),
        ]
        counts = tuple(torch.from_numpy(c).to(dtype).unsqueeze(1) for c in counts)
        degree = tuple(torch.from_numpy(np.asarray(k.sum(1)).ravel()).to(dtype).unsqueeze(1) for k in (out, into))
        ids = tuple(torch.from_numpy(i) for i in (np.full(len(v), self.user), nodes[v], nodes[x]))
        return shot, Site(
            t, at, torch.from_numpy(v), u, degree, torch.from_numpy(owner), torch.from_numpy(x), ids, counts
        )

    @torch.no_grad()
    def states(self, b: Backbone, p: dict, features: torch.Tensor) -> list:
        """Everything a read needs that does not depend on the planted edge."""
        labels = label_maps(p, b.n_layers)
        if b.n_layers != 3:
            raise NotImplementedError("the closed form covers three structural layers")
        out = []
        for nodes, place, shots, sites, _, v, u, _ in self.parts:
            h0 = spectral(p, "structural_layer.initial_node_mapper", features[nodes])
            wanted, sequence, kept, isolated = torch.cat([v, torch.tensor([u])]), [], {}, b.isolated(p, nodes)
            for t, (at, shot) in enumerate(zip(place, shots)):
                h, layers = h0[at], []
                for i, g in enumerate(labels):
                    parts = [shot.out_mean @ h, shot.out_label @ g, shot.in_mean @ h, shot.in_label @ g]
                    new = F.relu(
                        F.linear(
                            torch.cat(parts, 1),
                            p[f"structural_layer.conv_layers.{i}.weight"],
                            p[f"structural_layer.conv_layers.{i}.bias"],
                        )
                    )
                    after = operate(p, i, new + h if new.shape == h.shape else new, shot.nodes)
                    layers.append((h, *parts, after))
                    h = after
                full = isolated.index_put((at,), h)
                sequence.append(full[wanted])
                kept[t] = layers
            out.append((h0[u], torch.stack(sequence, 1), {s.shot: kept[s.shot] for s in sites}))
        return out

    @torch.no_grad()
    def read(
        self, b: Backbone, p: dict, states: list, user_row: torch.Tensor | None = None, trust: bool = True
    ) -> np.ndarray:
        """(3, candidates): trust logit, squared norm of the pair's embedding, trust logit of the user's half.

        `user_row` replaces the user's own input row. That is only valid while the user has no edge in the graph.
        """
        labels = label_maps(p, b.n_layers)
        head = p["regression_weights"][:, 1] - p["regression_weights"][:, 0]
        half, out = len(head) // 2, np.zeros((3, len(self.candidates)))
        for (_, _, _, sites, order, _, _, slot), (hu0, sequence, kept) in zip(self.parts, states):
            if user_row is not None:
                hu0 = spectral(p, "structural_layer.initial_node_mapper", user_row[None])[0]
            moved = [self._plant(p, kept[s.shot], s, hu0, [g[0 if trust else 1] for g in labels]) for s in sites]
            n = len(order)
            seq_v, seq_u = sequence[:n].clone(), sequence[n:].expand(n, -1, -1).clone()
            seq_u[torch.arange(n), slot], seq_v[torch.arange(n), slot] = (
                torch.cat([m[k] for m in moved]) for k in (0, 1)
            )
            z = b.final(p, torch.cat([seq_u, seq_v]))
            zu, zv = z[:n], z[n:]
            left = zu @ head[:half]
            out[:, order] = (
                torch.stack([left + zv @ head[half:], (zu**2).sum(1) + (zv**2).sum(1), left]).double().numpy()
            )
        return out

    @staticmethod
    def _plant(
        p: dict, layers: list, s: Site, hu0: torch.Tensor, planted: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u, v, x, owner, (d_out, d_in), (xu, ux, xv, vx), n = s.u, s.v, s.x, s.owner, s.degree, s.n, len(s.v)

        def layer(i: int, parts: tuple, before: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
            new = F.relu(
                F.linear(
                    torch.cat(parts, 1),
                    p[f"structural_layer.conv_layers.{i}.weight"],
                    p[f"structural_layer.conv_layers.{i}.bias"],
                )
            )
            return operate(p, i, new + before if new.shape == before.shape else new, ids)

        def spread(weight: torch.Tensor, change: torch.Tensor) -> torch.Tensor:
            return torch.zeros(n, change.shape[1], dtype=change.dtype).index_add_(0, owner, weight * change)

        hu, hv, change = hu0.expand(n, -1), layers[0][0][v], None
        for i, (h, out, out_label, into, in_label, after) in enumerate(layers):
            label = planted[i].expand(n, -1)
            # sums over the old neighbors, whose states may have moved in the layer before
            u_out, u_in = d_out[u] * out[u].expand(n, -1), into[u].expand(n, -1)
            v_out, v_in = out[v], d_in[v] * into[v]
            if change is not None:
                u_out, u_in = u_out + spread(ux, change), u_in + spread(xu, change) / d_in[u].clamp(min=1)
                v_out, v_in = v_out + spread(vx, change) / d_out[v].clamp(min=1), v_in + spread(xv, change)
            new_u = layer(
                i,
                (
                    (u_out + hv) / (d_out[u] + 1),
                    (d_out[u] * out_label[u] + label) / (d_out[u] + 1),
                    u_in,
                    in_label[u].expand(n, -1),
                ),
                hu,
                s.ids[0],
            )
            new_v = layer(
                i,
                (v_out, out_label[v], (v_in + hu) / (d_in[v] + 1), (d_in[v] * in_label[v] + label) / (d_in[v] + 1)),
                hv,
                s.ids[1],
            )
            if i == 1:  # the neighbors read the states that layer 1 gave the user and v
                du, dv = (hu - h[u])[owner], (hv - h[v])[owner]
                x_out = out[x] + (xu * du + xv * dv) / d_out[x].clamp(min=1)
                x_in = into[x] + (ux * du + vx * dv) / d_in[x].clamp(min=1)
                change = layer(1, (x_out, out_label[x], x_in, in_label[x]), h[x], s.ids[2]) - after[x]
            hu, hv = new_u, new_v
        return hu, hv
