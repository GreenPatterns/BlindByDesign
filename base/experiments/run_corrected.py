"""Helpers of the original training script: settings of a graph, the snapshots of the clients, and a graph without one node."""
import os
import sys
from copy import deepcopy

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from trustmodel.arg_parser import parameter_parser

BASE_DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "graphs")
DATASET_CFG = {"bitcoinotc": dict(num_nodes=5881), "bitcoinalpha": dict(num_nodes=3783)}


def setup_args(dataset, seed):
    args = parameter_parser()
    args.edge_path = os.path.join(BASE_DATA_PATH, f"{dataset}-rating.txt")
    args.data_path = os.path.join(BASE_DATA_PATH, f"{dataset}.csv")
    args.dataset = dataset
    args.num_nodes = DATASET_CFG[dataset]["num_nodes"]
    args.seed = seed
    return args


def client_snapshots_of(gs):
    """dict cid -> (edges_list, labels_list)."""
    out = {}
    for cid in gs.main_dictionary:
        d = gs.main_dictionary[cid]
        out[cid] = (d.get("client_edges", []), d.get("client_labels", []))
    return out


def remove_node(gs, u):
    """Return a deep copy of gs with all edges incident to u removed."""
    gs_clean = deepcopy(gs)
    for cid in gs_clean.main_dictionary:
        d = gs_clean.main_dictionary[cid]
        ce, cl = [], []
        for e, l in zip(d["client_edges"], d["client_labels"]):
            if len(e) == 0:
                ce.append(e.copy()); cl.append(l.copy()); continue
            m = (e[:, 0] != u) & (e[:, 1] != u)
            ce.append(e[m].copy()); cl.append(l[m].copy())
        d["client_edges"] = ce
        d["client_labels"] = cl
    return gs_clean
