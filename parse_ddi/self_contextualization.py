from __future__ import annotations

import torch
from torch import nn


class SelfSemanticContextualization(nn.Module):
    """Condition atom features on the molecule's own semantic profile."""

    def __init__(self, dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(dim)
        )
        self.head = nn.Linear(dim, dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("alpha", torch.tensor(0.1))

    def forward(self, nodes: torch.Tensor, batch: torch.Tensor,
                own_semantics: torch.Tensor) -> torch.Tensor:
        gamma = torch.tanh(self.head(self.encoder(own_semantics)))[batch]
        return nodes + self.alpha * gamma * nodes
