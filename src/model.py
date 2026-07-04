from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import GATv2Conv, GCNConv


class _ResidualGATBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, *, heads: int, dropout: float):
        super().__init__()
        self.conv = GATv2Conv(in_dim, out_dim, heads=int(heads), dropout=float(dropout))
        self.out_dim = int(out_dim) * int(heads)
        self.norm = nn.LayerNorm(self.out_dim)
        self.dropout = float(dropout)
        self.proj = None
        if int(in_dim) != int(self.out_dim):
            self.proj = nn.Linear(int(in_dim), int(self.out_dim), bias=False)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        h = self.conv(x, edge_index)
        h = F.elu(h)
        h = self.norm(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        res = x if self.proj is None else self.proj(x)
        return h + res


class GCNNodeClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)
        self.dropout = float(dropout)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        logits = self.head(x).squeeze(-1)
        return logits


class GATNodeClassifier(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.gat1 = GATv2Conv(in_dim, hidden_dim, heads=heads, dropout=dropout)
        self.gat2 = GATv2Conv(hidden_dim * heads, hidden_dim, heads=1, dropout=dropout)
        self.head = nn.Linear(hidden_dim, 1)
        self.dropout = float(dropout)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        x = self.gat1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gat2(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        logits = self.head(x).squeeze(-1)
        return logits


class PatchCNNEncoder(nn.Module):
    def __init__(self, ds: int, out_dim: int = 64):
        super().__init__()
        self.ds = int(ds)
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, int(out_dim)),
            nn.ReLU(inplace=True),
        )

    def forward(self, patch_flat: Tensor) -> Tensor:
        # patch_flat: [N, ds*ds] in [0,1]
        n = int(patch_flat.shape[0])
        x = patch_flat.reshape(n, 1, self.ds, self.ds)
        return self.net(x)


class HybridGATNodeClassifier(nn.Module):
    def __init__(
        self,
        handcrafted_dim: int,
        patch_ds: int,
        hidden_dim: int = 64,
        heads: int = 4,
        dropout: float = 0.2,
        cnn_out_dim: int = 64,
    ):
        super().__init__()
        self.handcrafted_dim = int(handcrafted_dim)
        self.patch_ds = int(patch_ds)
        self.patch_dim = int(self.patch_ds * self.patch_ds)
        self.enc = PatchCNNEncoder(ds=self.patch_ds, out_dim=int(cnn_out_dim))

        in_dim = int(self.handcrafted_dim + cnn_out_dim)
        self.gat1 = GATv2Conv(in_dim, hidden_dim, heads=heads, dropout=dropout)
        self.gat2 = GATv2Conv(hidden_dim * heads, hidden_dim, heads=1, dropout=dropout)
        self.head = nn.Linear(hidden_dim, 1)
        self.dropout = float(dropout)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        # x = [handcrafted, patch_pixels]
        h = x[:, : self.handcrafted_dim]
        p = x[:, self.handcrafted_dim : self.handcrafted_dim + self.patch_dim]
        p = p.clamp(0, 1)
        p_emb = self.enc(p)
        z = torch.cat([h, p_emb], dim=1)

        z = self.gat1(z, edge_index)
        z = F.elu(z)
        z = F.dropout(z, p=self.dropout, training=self.training)
        z = self.gat2(z, edge_index)
        z = F.elu(z)
        z = F.dropout(z, p=self.dropout, training=self.training)
        logits = self.head(z).squeeze(-1)
        return logits


class HybridGATResNodeClassifier(nn.Module):
    """
    Stronger than HybridGATNodeClassifier:
    - Residual GAT blocks + LayerNorm (more stable on small data)
    - Slightly deeper message passing (more context aggregation)
    - MLP head (better calibration than single linear)
    """

    def __init__(
        self,
        handcrafted_dim: int,
        patch_ds: int,
        hidden_dim: int = 64,
        heads: int = 4,
        dropout: float = 0.2,
        cnn_out_dim: int = 64,
    ):
        super().__init__()
        self.handcrafted_dim = int(handcrafted_dim)
        self.patch_ds = int(patch_ds)
        self.patch_dim = int(self.patch_ds * self.patch_ds)
        self.enc = PatchCNNEncoder(ds=self.patch_ds, out_dim=int(cnn_out_dim))

        in_dim = int(self.handcrafted_dim + cnn_out_dim)
        self.b1 = _ResidualGATBlock(in_dim, hidden_dim, heads=int(heads), dropout=float(dropout))
        self.b2 = _ResidualGATBlock(int(hidden_dim) * int(heads), hidden_dim, heads=int(heads), dropout=float(dropout))
        # final aggregation to hidden_dim with heads=1
        self.gat3 = GATv2Conv(int(hidden_dim) * int(heads), hidden_dim, heads=1, dropout=float(dropout))
        self.norm3 = nn.LayerNorm(int(hidden_dim))
        self.dropout = float(dropout)

        hd = int(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hd, max(16, hd // 2)),
            nn.ReLU(inplace=True),
            nn.Dropout(p=float(dropout)),
            nn.Linear(max(16, hd // 2), 1),
        )

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        h = x[:, : self.handcrafted_dim]
        p = x[:, self.handcrafted_dim : self.handcrafted_dim + self.patch_dim].clamp(0, 1)
        p_emb = self.enc(p)
        z = torch.cat([h, p_emb], dim=1)

        z = self.b1(z, edge_index)
        z = self.b2(z, edge_index)
        z = self.gat3(z, edge_index)
        z = F.elu(z)
        z = self.norm3(z)
        z = F.dropout(z, p=self.dropout, training=self.training)
        logits = self.head(z).squeeze(-1)
        return logits


class HybridGCNNodeClassifier(nn.Module):
    def __init__(
        self,
        handcrafted_dim: int,
        patch_ds: int,
        hidden_dim: int = 64,
        dropout: float = 0.2,
        cnn_out_dim: int = 64,
    ):
        super().__init__()
        self.handcrafted_dim = int(handcrafted_dim)
        self.patch_ds = int(patch_ds)
        self.patch_dim = int(self.patch_ds * self.patch_ds)
        self.enc = PatchCNNEncoder(ds=self.patch_ds, out_dim=int(cnn_out_dim))

        in_dim = int(self.handcrafted_dim + cnn_out_dim)
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)
        self.dropout = float(dropout)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        h = x[:, : self.handcrafted_dim]
        p = x[:, self.handcrafted_dim : self.handcrafted_dim + self.patch_dim]
        p = p.clamp(0, 1)
        p_emb = self.enc(p)
        z = torch.cat([h, p_emb], dim=1)

        z = self.conv1(z, edge_index)
        z = F.relu(z)
        z = F.dropout(z, p=self.dropout, training=self.training)
        z = self.conv2(z, edge_index)
        z = F.relu(z)
        z = F.dropout(z, p=self.dropout, training=self.training)
        logits = self.head(z).squeeze(-1)
        return logits


def build_model(kind: str, in_dim: int, hidden_dim: int = 64, *, handcrafted_dim: int | None = None, patch_ds: int = 8) -> nn.Module:
    kind = kind.lower().strip()
    if kind == "gcn":
        return GCNNodeClassifier(in_dim=in_dim, hidden_dim=hidden_dim)
    if kind == "gat":
        return GATNodeClassifier(in_dim=in_dim, hidden_dim=hidden_dim)
    if kind == "gcn_hybrid":
        if handcrafted_dim is None:
            raise ValueError("handcrafted_dim is required for gcn_hybrid")
        return HybridGCNNodeClassifier(handcrafted_dim=int(handcrafted_dim), patch_ds=int(patch_ds), hidden_dim=hidden_dim)
    if kind == "gat_hybrid":
        if handcrafted_dim is None:
            raise ValueError("handcrafted_dim is required for gat_hybrid")
        return HybridGATNodeClassifier(handcrafted_dim=int(handcrafted_dim), patch_ds=int(patch_ds), hidden_dim=hidden_dim)
    if kind == "gat_hybrid_res":
        if handcrafted_dim is None:
            raise ValueError("handcrafted_dim is required for gat_hybrid_res")
        return HybridGATResNodeClassifier(handcrafted_dim=int(handcrafted_dim), patch_ds=int(patch_ds), hidden_dim=hidden_dim)
    raise ValueError("model must be one of: gcn, gat, gcn_hybrid, gat_hybrid, gat_hybrid_res")

