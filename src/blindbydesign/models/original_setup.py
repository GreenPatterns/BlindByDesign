"""Settings of a graph in the form that the original training loop reads, and the snapshots of its clients."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

from blindbydesign import config
from blindbydesign.paths import GRAPHS


def setup_args(dataset: str, seed: int) -> SimpleNamespace:
    """Everything that the trust model, its data loader and its training loop read, from configs/graphs.yaml and configs/model.yaml."""
    graph, network, training = (
        config.load("graphs")[dataset],
        config.load("model")["network"],
        config.load("model")["training"],
    )
    return SimpleNamespace(
        dataset=dataset,
        edge_path=str(GRAPHS / f"{dataset}-rating.txt"),
        data_path=str(GRAPHS / f"{dataset}.csv"),
        num_nodes=graph["nodes"],
        seed=seed,
        layers=list(network["layers"]),
        attention_head=network["attention_heads"],
        dropout=network["dropout"],
        feature_alpha=network["feature_alpha"],
        top_k_ratio=network["top_k_ratio"],
        base_window=network["base_window"],
        state_size=network["state_size"],
        time_slots=training["snapshots"],
        total_client=training["clients"],
        com_round=training["rounds"],
        epochs=training["steps_per_prefix"],
        lr=training["learning_rate"],
        weight_decay=training["weight_decay"],
        train_time_slots=2,
        max_snapshots_inaClient=0,
    )


def client_snapshots_of(graph) -> dict:
    """Client -> (edges of its snapshots, labels of its snapshots)."""
    return {
        client: (d.get("client_edges", []), d.get("client_labels", [])) for client, d in graph.main_dictionary.items()
    }


def remove_node(gs, u):
    """Return a deep copy of gs with all edges incident to u removed."""
    gs_clean = deepcopy(gs)
    for cid in gs_clean.main_dictionary:
        d = gs_clean.main_dictionary[cid]
        ce, cl = [], []
        for e, l in zip(d["client_edges"], d["client_labels"]):
            if len(e) == 0:
                ce.append(e.copy())
                cl.append(l.copy())
                continue
            m = (e[:, 0] != u) & (e[:, 1] != u)
            ce.append(e[m].copy())
            cl.append(l[m].copy())
        d["client_edges"] = ce
        d["client_labels"] = cl
    return gs_clean
