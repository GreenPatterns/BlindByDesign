"""The edge list, the input features and the scores of the original training loop."""

import networkx as nx
import numpy as np
import scipy.sparse
import torch
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score


def read_graph(args):
    edges = {}
    ecount = 0
    ncount = []
    edg = []
    lab = []

    with open(args.edge_path) as dataset:
        for edge in dataset:
            ecount += 1
            ncount.append(edge.split()[0])
            ncount.append(edge.split()[1])
            edg.append(list(map(float, edge.split()[0:2])))
            lab.append(list(map(float, edge.split()[2:])))

    edges["labels"] = np.array(lab)
    edges["edges"] = np.array(edg)
    edges["ecount"] = ecount
    edges["ncount"] = len(set(ncount))  # Node Count
    return edges


def setup_features2(graph_data, seed, dim=16, alpha=5.0):
    rng = np.random.default_rng(seed)
    num_nodes = graph_data["ncount"]
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from(graph_data["edges"])
    A = nx.to_scipy_sparse_array(G, format="csr", dtype=np.float64)
    A = A + scipy.sparse.eye(num_nodes)
    deg = np.array(A.sum(axis=1)).flatten()
    deg_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    D_inv_sqrt = scipy.sparse.diags(deg_inv_sqrt)
    A_hat = D_inv_sqrt @ A @ D_inv_sqrt
    X = rng.normal(0, 1, (num_nodes, dim))
    trajectory = [X]
    steps_per_node = np.maximum(1, np.floor(alpha / (deg + 1)).astype(int))
    max_steps = int(steps_per_node.max())
    X_cur = X.copy()
    active = np.ones(num_nodes, dtype=bool)
    for step in range(max_steps):
        X_next = X_cur.copy()
        X_next[active] = A_hat[active][:, :] @ X_cur
        trajectory.append(X_next)
        steps_per_node[active] -= 1
        active &= steps_per_node > 0
        if not active.any():
            break
        X_cur = X_next
    embeddings = np.mean(trajectory, axis=0)
    mu = embeddings.mean(axis=0, keepdims=True)
    sigma = embeddings.std(axis=0, keepdims=True)
    sigma[sigma == 0] = 1.0
    embeddings = (embeddings - mu) / sigma
    return embeddings.astype(np.float32)


def calculate_auc(scores, label):
    label_vector = [int(line[0]) for line in label]  # First column is class label (0 or 1)
    prediction_vector = torch.argmax(scores, dim=1)

    acc_balanced = balanced_accuracy_score(label_vector, prediction_vector.cpu())
    mcc = matthews_corrcoef(label_vector, prediction_vector.cpu())

    f1_micro = f1_score(label_vector, prediction_vector.cpu(), average="micro")
    f1_macro = f1_score(label_vector, prediction_vector.cpu(), average="macro")

    prediction_pr = scores[:, 1]
    auc = roc_auc_score(label_vector, prediction_pr.cpu().detach().numpy())
    precision = average_precision_score(label_vector, prediction_pr.cpu().detach().numpy())  # average precision
    return mcc, auc, acc_balanced, precision, f1_micro, f1_macro
