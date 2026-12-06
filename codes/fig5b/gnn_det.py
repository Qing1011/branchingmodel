"""
gnn_det.py — the SAME GNN encoder as bll_gnn.py but with a DETERMINISTIC last layer.

We train this deterministically (MSE + weight decay): stable, no ELBO-sampling
divergence. Uncertainty is then supplied post-hoc by a last-layer Laplace / Bayesian
linear regression on the frozen 8-d features (see posthoc_laplace.py). Training the
encoder deterministically and Bayes-ifying only the final linear layer is the standard
"last-layer Laplace" recipe — still a GNN with a Bayesian last layer, just fit post-hoc.
"""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool


class GNNDet(nn.Module):
    def __init__(self, num_node_features, hidden_channels=128, norm="batch", dropout=0.1):
        super().__init__()
        self.conv1 = GCNConv(num_node_features, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, 64)
        self.conv3 = GCNConv(64, 32)
        # "batch" preserves cross-outbreak magnitude (r-signal); "layer" (manuscript)
        # normalises within each graph.  Swappable for the A/B comparison.
        self.post_pool_norm = nn.BatchNorm1d(32) if norm == "batch" else nn.LayerNorm(32)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(32, 8)
        self.head = nn.Linear(8, 1)          # deterministic; Laplace-ified post-hoc

    def features(self, data):
        """8-d penultimate features that feed the last linear layer."""
        x, edge_index, batch = data.x, data.edge_index, data.batch
        ew = getattr(data, "edge_attr", None)
        x = F.elu(self.conv1(x, edge_index, edge_weight=ew))
        x = F.elu(self.conv2(x, edge_index, edge_weight=ew))
        x = F.elu(self.conv3(x, edge_index, edge_weight=ew))
        x = self.dropout(x)
        x = global_mean_pool(x, batch)
        x = self.post_pool_norm(x)
        return F.elu(self.fc(x))

    def forward(self, data):
        return self.head(self.features(data))       # log r
