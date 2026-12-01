"""PyTorch zaman serisi derin öğrenme mimarileri: 1D-CNN ve Attention Bi-LSTM."""

from __future__ import annotations

import torch
import torch.nn as nn


class TemporalCNN(nn.Module):
    """Çok ölçekli 1D-CNN (Temporal Convolutional Network) RUL regresyon modeli."""

    def __init__(self, in_channels: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(64, 96, kernel_size=5, padding=2),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(96, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(128 * 3, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> (B, C, T)
        h = self.conv_block(x.transpose(1, 2))
        avg_pool = h.mean(dim=-1)
        max_pool = h.max(dim=-1).values
        last_step = h[:, :, -1]
        pooled = torch.cat([avg_pool, max_pool, last_step], dim=-1)
        return self.head(pooled).squeeze(-1)


class AttentionBiLSTM(nn.Module):
    """Zamansal dikkat (Temporal Attention) havuzlamalı Çift Yönlü LSTM RUL modeli."""

    def __init__(
        self,
        in_channels: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        feat_dim = hidden_size * 2
        self.attn = nn.Sequential(
            nn.Linear(feat_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )
        self.head = nn.Sequential(
            nn.Linear(feat_dim * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        out, _ = self.lstm(x)
        weights = torch.softmax(self.attn(out), dim=1)  # (B, T, 1)
        context = torch.sum(weights * out, dim=1)       # (B, 2H)
        last_step = out[:, -1, :]                       # (B, 2H)
        pooled = torch.cat([context, last_step], dim=-1)
        return self.head(pooled).squeeze(-1)


def create_deep_model(arch: str, in_channels: int) -> nn.Module:
    """Mimari adına göre PyTorch modeli oluşturur."""
    if arch == "cnn1d":
        return TemporalCNN(in_channels=in_channels, dropout=0.25)
    if arch == "bilstm":
        return AttentionBiLSTM(in_channels=in_channels, hidden_size=64, num_layers=2, dropout=0.25)
    raise ValueError(f"Bilinmeyen derin öğrenme mimarisi: {arch}")
