"""The trust model: message passing per snapshot, a temporal layer, and a linear head on pairs of nodes."""

import numpy as np
import torch
import torch.nn.init as init
from torch.nn import Parameter

from blindbydesign.models.trustmodel.s3r import S3R
from blindbydesign.models.trustmodel.structure_layer import StructuralNetwork
from blindbydesign.models.trustmodel.utils import read_graph, setup_features2


class LocalTrustModel(torch.nn.Module):
    def __init__(self, device, args, exclude_nodes=None):
        super(LocalTrustModel, self).__init__()
        self.args = args
        torch.manual_seed(self.args.seed)
        self.device = device
        self.input_dim = self.args.layers[-1]
        graph_data = read_graph(args)
        # exclude_nodes: when retraining after a deletion request, the deleted
        # users' edges must not influence feature construction either — the
        # feature propagation below runs over the graph adjacency, so leaving
        # them in would leak deleted edges into every downstream model.
        if exclude_nodes:
            ex = set(int(n) for n in exclude_nodes)
            keep = np.array([(int(e[0]) not in ex) and (int(e[1]) not in ex) for e in graph_data["edges"]], dtype=bool)
            graph_data = {
                "edges": graph_data["edges"][keep],
                "labels": graph_data["labels"][keep],
                "ecount": int(keep.sum()),
                "ncount": graph_data["ncount"],
            }
        self.X = torch.from_numpy(
            setup_features2(
                graph_data,
                seed=self.args.seed,
                dim=int(self.args.layers[-1]),
                alpha=float(self.args.feature_alpha),
            )
        ).to(device)
        self.dropout = self.args.dropout
        self.num_labels = torch.from_numpy(np.array(2, dtype=np.int64)).type(torch.long).to(device)
        self.build_model()
        self.regression_weights = Parameter(torch.Tensor(self.args.layers[-1] * 2, self.num_labels))
        init.xavier_normal_(self.regression_weights)

    def build_model(self):
        self.structural_layer = StructuralNetwork(self.device, self.args, self.X, self.num_labels).to(self.device)
        config = {
            "input_dim": self.args.layers[-1],
            "n_heads": self.args.attention_head,
            "max_seq_len": self.args.max_snapshots_inaClient,
            "dropout": self.args.dropout,
            "top_k_ratio": self.args.top_k_ratio,
            "base_window": self.args.base_window,
            "residual": True,
            "seed": self.args.seed,
            "d_state": self.args.state_size,
        }

        self.SSM_attention_temporal_layer = S3R(**config).to(self.device)

    def set_features(self, X):
        """Install a new deterministic node-feature matrix on an existing model.

        The forward pass reads StructuralNetwork.X_raw, which is bound at
        construction time (build_model -> StructuralNetwork.__init__). Assigning
        only self.X rebinds an attribute nothing reads, so post-deletion features
        never reach the model. Both references must be updated together.

        X is a plain tensor attribute, not a parameter or buffer, so it is absent
        from state_dict(); callers that load weights into another model instance
        must call set_features() there as well.
        """
        X = X.to(self.device)
        self.X = X
        self.structural_layer.X_raw = X

    def forward(self, train_edges, train_labels, T):
        structural_out = []

        for i in range(T):
            Ed = torch.from_numpy(np.array(train_edges[i], dtype=np.int64).T).type(torch.long).to(self.device)
            Lb = torch.from_numpy(np.array(train_labels[i], dtype=np.float32)).type(torch.float).to(self.device)
            current = self.structural_layer(Ed, Lb)
            structural_out.append(current)

        structural_out = torch.stack(structural_out).permute(1, 0, 2)
        temporal_all = self.SSM_attention_temporal_layer(structural_out)

        temporal_out = temporal_all[:, -1, :].squeeze()  # [N,F]
        return temporal_out
