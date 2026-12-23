from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GINConv

from .self_contextualization import SelfSemanticContextualization


class MolecularGraphEncoder(nn.Module):
    """Shared two-layer GIN followed by self-semantic contextualization."""

    def __init__(self, node_dim: int = 5, hidden_dim: int = 128) -> None:
        super().__init__()
        self.gin_layers = nn.ModuleList()
        self.gin_norms = nn.ModuleList()
        for index in range(2):
            input_dim = node_dim if index == 0 else hidden_dim
            mlp = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.gin_layers.append(GINConv(mlp, train_eps=True))
            self.gin_norms.append(nn.BatchNorm1d(hidden_dim))
        self.self_condition = SelfSemanticContextualization(hidden_dim)

    def forward(self, graph, own_semantics: torch.Tensor) -> torch.Tensor:
        nodes = graph.x
        for convolution, normalization in zip(self.gin_layers, self.gin_norms):
            nodes = torch.relu(normalization(convolution(nodes, graph.edge_index)))
        return self.self_condition(nodes, graph.batch, own_semantics)
