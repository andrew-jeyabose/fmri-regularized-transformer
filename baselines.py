"""
Baseline Comparison Models for rs-fMRI Classification.

All models accept the same input interface as RegularizedTransformer:
    forward(x, mask)  where x: (B, num_nodes, T), mask: (B, T)

Models implemented:
    CNN1D_Model       — 1D CNN on projected node features over time
    CNN2D_Model       — 2D CNN treating fMRI as spatial image per time step
    LSTM_Model        — Bidirectional LSTM with attention pooling
    GRU_Model         — Bidirectional GRU with final hidden state
    GCN_Model         — Graph Convolutional Network on functional connectivity graph
    GAT_Model         — Graph Attention Network on functional connectivity graph
    CNN_LSTM_Model    — Hybrid: spatial CNN followed by LSTM
    AttentionOnly_Model — Single-layer multi-head attention (no transformer depth)
    MLP_Model         — Flattened MLP baseline

All graph models (GCN, GAT) construct a functional connectivity graph on-the-fly
by computing Pearson correlation across ROI time series and thresholding to retain
the top 10–15% of edges by absolute strength.

Usage:
    from models.baselines import MODEL_REGISTRY, create_model
    model = create_model("lstm", num_nodes=200, max_length=300)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATConv, GCNConv, global_mean_pool


# ── 1D CNN ───────────────────────────────────────────────────────────────────

class CNN1D_Model(nn.Module):
    """1D CNN applied to projected ROI time series."""

    def __init__(self, num_nodes: int, max_length: int, num_classes: int = 2):
        super().__init__()
        self.node_projection = nn.Linear(num_nodes, 64)
        self.conv_layers = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=7, padding=3),
            nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3), nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3), nn.MaxPool1d(2),
            nn.Conv1d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.AdaptiveMaxPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 64),  nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        x = x.permute(0, 2, 1)          # (B, T, nodes)
        x = self.node_projection(x)      # (B, T, 64)
        x = x.permute(0, 2, 1)          # (B, 64, T)
        x = self.conv_layers(x).squeeze(-1)
        return F.log_softmax(self.classifier(x), dim=1)


# ── 2D CNN ───────────────────────────────────────────────────────────────────

class CNN2D_Model(nn.Module):
    """2D CNN treating each time step as a spatial image."""

    def __init__(self, num_nodes: int, max_length: int, num_classes: int = 2):
        super().__init__()
        self.height = int(np.sqrt(num_nodes))
        self.width  = num_nodes // self.height
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Dropout2d(0.3),
        )
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(128 * 16, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256), nn.ReLU(), nn.AdaptiveMaxPool1d(1), nn.Dropout(0.4),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        B, nodes, T = x.shape
        x_s = x.permute(0, 2, 1).reshape(B * T, 1, self.height, self.width)
        x_s = self.conv_layers(x_s)                          # (B*T, 128, 4, 4)
        x_t = x_s.view(B, T, -1).permute(0, 2, 1)
        x_t = self.temporal_conv(x_t).squeeze(-1)
        return F.log_softmax(self.classifier(x_t), dim=1)


# ── Bidirectional LSTM ────────────────────────────────────────────────────────

class LSTM_Model(nn.Module):
    """Bidirectional LSTM with additive attention pooling."""

    def __init__(self, num_nodes: int, max_length: int, num_classes: int = 2):
        super().__init__()
        self.node_embed = nn.Linear(num_nodes, 128)
        self.lstm = nn.LSTM(128, 256, num_layers=3, dropout=0.3,
                            batch_first=True, bidirectional=True)
        self.attention = nn.Sequential(
            nn.Linear(512, 256), nn.Tanh(), nn.Linear(256, 1), nn.Softmax(dim=1)
        )
        self.classifier = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, 64),  nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        x = self.node_embed(x.permute(0, 2, 1))     # (B, T, 128)
        lstm_out, _ = self.lstm(x)                   # (B, T, 512)
        attn_w = self.attention(lstm_out)
        if mask is not None:
            attn_w = attn_w * mask.unsqueeze(-1)
            attn_w = F.softmax(attn_w, dim=1)
        context = (lstm_out * attn_w).sum(dim=1)
        return F.log_softmax(self.classifier(context), dim=1)


# ── Bidirectional GRU ─────────────────────────────────────────────────────────

class GRU_Model(nn.Module):
    """Bidirectional GRU using concatenated final hidden states."""

    def __init__(self, num_nodes: int, max_length: int, num_classes: int = 2):
        super().__init__()
        self.node_embed = nn.Sequential(
            nn.Linear(num_nodes, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.2)
        )
        self.gru = nn.GRU(128, 256, num_layers=2, dropout=0.3,
                          batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        x = self.node_embed(x.permute(0, 2, 1))
        _, hidden = self.gru(x)
        out = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return F.log_softmax(self.classifier(out), dim=1)


# ── GCN ──────────────────────────────────────────────────────────────────────

class GCN_Model(nn.Module):
    """
    Graph Convolutional Network on a functional connectivity graph.

    Graph construction: Pearson correlation matrix thresholded at the 90th
    percentile of absolute edge weights. Node features: ROI time series.
    """

    def __init__(self, num_nodes: int, max_length: int, num_classes: int = 2):
        super().__init__()
        self.gcn1 = GCNConv(max_length, 128)
        self.gcn2 = GCNConv(128, 256)
        self.gcn3 = GCNConv(256, 128)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(64, num_classes),
        )

    def _build_graph_batch(self, x: torch.Tensor) -> Batch:
        graphs = []
        for i in range(x.shape[0]):
            corr   = torch.corrcoef(x[i])
            thresh = torch.quantile(torch.abs(corr), 0.9)
            edges  = torch.nonzero(torch.abs(corr) > thresh, as_tuple=False).t()
            graphs.append(Data(x=x[i].T, edge_index=edges))
        return Batch.from_data_list(graphs)

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        g  = self._build_graph_batch(x)
        h  = F.relu(self.gcn1(g.x, g.edge_index))
        h  = self.dropout(h)
        h  = F.relu(self.gcn2(h, g.edge_index))
        h  = self.dropout(h)
        h  = self.gcn3(h, g.edge_index)
        h  = global_mean_pool(h, g.batch)
        return F.log_softmax(self.classifier(h), dim=1)


# ── GAT ──────────────────────────────────────────────────────────────────────

class GAT_Model(nn.Module):
    """
    Graph Attention Network on a functional connectivity graph.

    Graph construction: Pearson correlation thresholded at 85th percentile.
    Multi-head attention in layers 1 and 2 captures diverse connectivity patterns.
    """

    def __init__(self, num_nodes: int, max_length: int, num_classes: int = 2):
        super().__init__()
        self.gat1 = GATConv(max_length, 128, heads=4, dropout=0.3)
        self.gat2 = GATConv(512,        256, heads=2, dropout=0.3)
        self.gat3 = GATConv(512,        128, heads=1, dropout=0.3)
        self.classifier = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(64, num_classes),
        )

    def _build_graph_batch(self, x: torch.Tensor) -> Batch:
        graphs = []
        for i in range(x.shape[0]):
            corr   = torch.corrcoef(x[i])
            thresh = torch.quantile(torch.abs(corr), 0.85)
            edges  = torch.nonzero(torch.abs(corr) > thresh, as_tuple=False).t()
            graphs.append(Data(x=x[i].T, edge_index=edges))
        return Batch.from_data_list(graphs)

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        g = self._build_graph_batch(x)
        h = F.elu(self.gat1(g.x, g.edge_index))
        h = F.elu(self.gat2(h,   g.edge_index))
        h = self.gat3(h, g.edge_index)
        h = global_mean_pool(h, g.batch)
        return F.log_softmax(self.classifier(h), dim=1)


# ── CNN-LSTM Hybrid ───────────────────────────────────────────────────────────

class CNN_LSTM_Model(nn.Module):
    """Hybrid: spatial 1D CNN extracts local features, LSTM models temporal dependencies."""

    def __init__(self, num_nodes: int, max_length: int, num_classes: int = 2):
        super().__init__()
        self.spatial_conv = nn.Sequential(
            nn.Conv1d(num_nodes, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.lstm = nn.LSTM(128, 256, num_layers=2, batch_first=True, dropout=0.3)
        self.classifier = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        x = self.spatial_conv(x).permute(0, 2, 1)   # (B, T, 128)
        _, (h, _) = self.lstm(x)
        return F.log_softmax(self.classifier(h[-1]), dim=1)


# ── Attention-Only ────────────────────────────────────────────────────────────

class AttentionOnly_Model(nn.Module):
    """Single-layer multi-head self-attention (no feedforward or stacking)."""

    def __init__(self, num_nodes: int, max_length: int, num_classes: int = 2):
        super().__init__()
        self.node_embed   = nn.Linear(num_nodes, 128)
        self.multihead_attn = nn.MultiheadAttention(128, num_heads=8,
                                                    dropout=0.3, batch_first=True)
        self.norm         = nn.LayerNorm(128)
        self.classifier   = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        x = self.node_embed(x.permute(0, 2, 1))
        key_mask = (mask == 0) if mask is not None else None
        attn_out, _ = self.multihead_attn(x, x, x, key_padding_mask=key_mask)
        x = self.norm(x + attn_out)
        if mask is not None:
            x = (x * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        else:
            x = x.mean(dim=1)
        return F.log_softmax(self.classifier(x), dim=1)


# ── MLP Baseline ─────────────────────────────────────────────────────────────

class MLP_Model(nn.Module):
    """Flattened MLP — simple baseline with no temporal structure."""

    def __init__(self, num_nodes: int, max_length: int, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_nodes * max_length, 1024), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(512, 256),  nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 64),   nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        return F.log_softmax(self.net(x.view(x.size(0), -1)), dim=1)


# ── Registry ──────────────────────────────────────────────────────────────────

MODEL_REGISTRY = {
    "regularized_transformer": None,   # Imported from models.transformer
    "cnn1d":           CNN1D_Model,
    "cnn2d":           CNN2D_Model,
    "lstm":            LSTM_Model,
    "gru":             GRU_Model,
    "gcn":             GCN_Model,
    "gat":             GAT_Model,
    "cnn_lstm":        CNN_LSTM_Model,
    "attention_only":  AttentionOnly_Model,
    "mlp":             MLP_Model,
}


def create_model(
    name:        str,
    num_nodes:   int,
    max_length:  int,
    num_classes: int = 2,
) -> nn.Module:
    """
    Instantiate a model by name.

    Args:
        name        (str): Key from MODEL_REGISTRY.
        num_nodes   (int): Number of brain parcels.
        max_length  (int): Padded sequence length.
        num_classes (int): Number of output classes.

    Returns:
        nn.Module: Instantiated model.
    """
    from models.transformer import RegularizedTransformer

    if name == "regularized_transformer":
        return RegularizedTransformer(num_nodes, max_length, num_classes)

    if name not in MODEL_REGISTRY or MODEL_REGISTRY[name] is None:
        raise ValueError(
            f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[name](num_nodes, max_length, num_classes)
