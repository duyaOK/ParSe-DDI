from __future__ import annotations

import math

import torch
from torch import nn
from torch_geometric.utils import scatter, softmax


class PartnerSpecificSemanticAtomRefinement(nn.Module):
    """Compute partner-conditioned atom attention and value messages."""

    def __init__(self, dim: int = 128, temperature: float = 0.5,
                 dropout: float = 0.1, initial_node_gate: float = 0.15,
                 initial_graph_gate: float = 0.15) -> None:
        super().__init__()
        self.dim = dim
        self.temperature = float(temperature)
        self.query_projection = nn.Linear(dim, dim)
        self.query_norm = nn.LayerNorm(dim)
        self.key_projection = nn.Linear(dim, dim)
        self.key_norm = nn.LayerNorm(dim)
        self.condition_projection = nn.Linear(dim, dim)
        self.interaction_mlp = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.raw_node_gate = nn.Parameter(
            torch.tensor(math.log(initial_node_gate / (1.0 - initial_node_gate)))
        )
        self.raw_graph_gate = nn.Parameter(
            torch.tensor(math.log(initial_graph_gate / (1.0 - initial_graph_gate)))
        )

    @property
    def lambda_node(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_node_gate)

    @property
    def lambda_graph(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_graph_gate)

    def forward(self, nodes_self: torch.Tensor, batch: torch.Tensor,
                partner_semantics: torch.Tensor, reconstruct_nodes: bool = False) -> dict:
        query = self.query_norm(self.query_projection(partner_semantics))
        keys = self.key_norm(self.key_projection(nodes_self))
        scores = (keys * query[batch]).sum(dim=-1) / (
            self.temperature * math.sqrt(self.dim)
        )
        attention = softmax(scores, batch)
        atom_query = self.condition_projection(query)[batch]
        interaction_input = torch.cat(
            [nodes_self, atom_query, nodes_self * atom_query,
             torch.abs(nodes_self - atom_query)], dim=-1
        )
        values = self.interaction_mlp(interaction_input)
        weighted = attention.unsqueeze(-1) * values
        residual_summary = scatter(weighted, batch, dim=0, reduce="sum")
        result = {
            "query": query,
            "keys": keys,
            "partner_attention": attention,
            "interaction_values": values,
            "weighted_messages": weighted,
            "weighted_messages_unmasked": weighted,
            "residual_summary": residual_summary,
            "lambda_node": self.lambda_node,
            "lambda_graph": self.lambda_graph,
        }
        if reconstruct_nodes:
            result["nodes_pair"] = nodes_self + self.lambda_node * weighted
        return result
