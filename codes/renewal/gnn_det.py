"""
gnn_det.py — deterministic BLL-GNN encoder for the metapop train-DGP experiment.
IDENTICAL architecture to the manuscript's Fig-5a model (fig5a_clean_build/gnn_det.py):
GCN(49->128->64->32) -> BatchNorm(32) -> Dropout -> fc(32->8) -> head(8->1).

Trained deterministically (MSE + weight decay); uncertainty is supplied post-hoc by a
last-layer Laplace / Bayesian linear regression on the frozen 8-d features
(posthoc_laplace.py). BatchNorm (not the manuscript's LayerNorm) preserves the
cross-outbreak magnitude that carries the r-signal.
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
