"""GNNDelete's released model on LocalTrustModel: the frozen model with a deletion operator after every structural layer.

After the authors' public code (github.com/mims-harvard/GNNDelete, MIT licence; framework/models/deletion.py). The tests
check_readout.py and check_link.py compare the faster code of code/ with this one.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DeletionLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.deletion_weight = nn.Parameter(torch.ones(dim, dim) / 1000)

    def forward(self, x, mask):
        if mask is None:
            return x
        new = x.clone()
        new[mask] = torch.matmul(new[mask], self.deletion_weight)
        return new


class DeletedStructural(nn.Module):
    """StructuralNetwork (base variant) with a deletion operator after every layer.
    X_raw may hold B stacked copies of the N nodes (batched plant-and-score); the
    masks are tiled to match."""

    def __init__(self, sn, masks):
        super().__init__()
        self.sn = sn
        self.dels = nn.ModuleList([DeletionLayer(d) for d in sn.neurons])
        for i, m in enumerate(masks):
            self.register_buffer(f"mask{i}", m)
        self.n_masks = len(masks)
        self.X_raw = sn.X_raw
        self.N = sn.X_raw.shape[0]

    def forward(self, edge_index, edge_label):
        sn = self.sn
        x = self.X_raw.to(sn.device)
        if sn.projection is not None:
            x = sn.projection(x)
        mu = sn.initial_node_mapper(x)
        reps = x.shape[0] // self.N
        for i, layer in enumerate(sn.conv_layers):
            new = layer(F.dropout(mu, sn.dropout, training=self.training), edge_index, edge_label)
            mu = new + mu if new.shape == mu.shape else new
            m = getattr(self, f"mask{i}")
            mu = self.dels[i](mu, m if reps == 1 else m.repeat(reps))
        return mu


class GNNDeleteModel(nn.Module):
    """The released GNNDelete model: frozen LocalTrustModel plus trained deletion operators."""

    def __init__(self, base, masks):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.device = base.device
        self.structural_layer = DeletedStructural(base.structural_layer, masks).to(self.device)
        self.SSM_attention_temporal_layer = base.SSM_attention_temporal_layer
        self.regression_weights = base.regression_weights
        self.X = base.X

    def set_features(self, X):
        X = X.to(self.device)
        self.X = X
        self.base.set_features(X)
        self.structural_layer.X_raw = X

    def forward(self, train_edges, train_labels, T):
        outs = []
        for i in range(T):
            Ed = torch.from_numpy(np.array(train_edges[i], dtype=np.int64).T).long().to(self.device)
            Lb = torch.from_numpy(np.array(train_labels[i], dtype=np.float32)).float().to(self.device)
            outs.append(self.structural_layer(Ed, Lb))
        S = torch.stack(outs).permute(1, 0, 2)
        return self.SSM_attention_temporal_layer(S)[:, -1, :].squeeze()
