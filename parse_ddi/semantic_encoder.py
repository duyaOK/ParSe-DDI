from __future__ import annotations

import torch
from torch import nn


class SemanticEncoder(nn.Module):
    """Project a frozen pharmacological semantic profile into model space."""

    def __init__(self, raw_dim: int = 256, hidden_dim: int = 256,
                 output_dim: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(raw_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, semantics: torch.Tensor) -> torch.Tensor:
        return self.net(semantics)
