from __future__ import annotations

import torch
from torch import nn

from .fusion import fuse_drug, fuse_pair
from .graph_encoder import MolecularGraphEncoder
from .partner_refinement import PartnerSpecificSemanticAtomRefinement
from .residual_readout import partner_residual_readout
from .semantic_encoder import SemanticEncoder


class ParSeDDI(nn.Module):
    """Partner-Aware Semantic-Guided Representation Adaptation for DDI prediction."""

    def __init__(self, node_dim: int = 5, hidden_dim: int = 128,
                 raw_text_dim: int = 256, num_classes: int = 86,
                 head_hidden_dim: int = 256, dropout: float = 0.2,
                 attention_temperature: float = 0.5,
                 direct_text_dropout: float = 0.2) -> None:
        super().__init__()
        # Attribute names intentionally retain checkpoint compatibility.
        self.text_projection = SemanticEncoder(raw_text_dim, 256, hidden_dim, dropout)
        self.graph_encoder = MolecularGraphEncoder(node_dim, hidden_dim)
        self.partner_atom_attention = PartnerSpecificSemanticAtomRefinement(
            hidden_dim, attention_temperature
        )
        self.direct_text_dropout = nn.Dropout(direct_text_dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2 * 4, head_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, num_classes),
        )

    def encode_inputs(self, graph_a, graph_b, text_a: torch.Tensor,
                      text_b: torch.Tensor) -> dict:
        projected_a = self.text_projection(text_a)
        projected_b = self.text_projection(text_b)
        nodes_a_self = self.graph_encoder(graph_a, projected_a)
        nodes_b_self = self.graph_encoder(graph_b, projected_b)
        return {
            "graph_a": graph_a,
            "graph_b": graph_b,
            "text_a": projected_a,
            "text_b": projected_b,
            "direct_a": self.direct_text_dropout(projected_a),
            "direct_b": self.direct_text_dropout(projected_b),
            "nodes_a_self": nodes_a_self,
            "nodes_b_self": nodes_b_self,
        }

    def _readout(self, encoded: dict, side: str,
                 partner_semantics: torch.Tensor, reconstruct_nodes: bool) -> tuple:
        graph = encoded[f"graph_{side}"]
        nodes = encoded[f"nodes_{side}_self"]
        refinement = self.partner_atom_attention(
            nodes, graph.batch, partner_semantics, reconstruct_nodes=reconstruct_nodes
        )
        return partner_residual_readout(nodes, graph.batch, refinement)

    def classify_encoded(self, encoded: dict, partner_a: torch.Tensor | None = None,
                         partner_b: torch.Tensor | None = None,
                         return_details: bool = False,
                         direct_text: tuple[torch.Tensor, torch.Tensor] | None = None,
                         reconstruct_nodes: bool = False):
        partner_a = encoded["text_b"] if partner_a is None else partner_a
        partner_b = encoded["text_a"] if partner_b is None else partner_b
        graph_a_pair, details_a = self._readout(
            encoded, "a", partner_a, reconstruct_nodes
        )
        graph_b_pair, details_b = self._readout(
            encoded, "b", partner_b, reconstruct_nodes
        )
        direct_a, direct_b = (
            direct_text if direct_text is not None
            else (encoded["direct_a"], encoded["direct_b"])
        )
        drug_a = fuse_drug(graph_a_pair, direct_a)
        drug_b = fuse_drug(graph_b_pair, direct_b)
        pair = fuse_pair(drug_a, drug_b)
        logits = self.head(pair)
        if not return_details:
            return logits
        details_a["drug_repr"] = drug_a
        details_b["drug_repr"] = drug_b
        return logits, {"a": details_a, "b": details_b, "pair_repr": pair}

    def forward(self, graph_a, graph_b, text_a: torch.Tensor,
                text_b: torch.Tensor, return_details: bool = False,
                partner_text_a: torch.Tensor | None = None,
                partner_text_b: torch.Tensor | None = None,
                reconstruct_nodes: bool = False):
        encoded = self.encode_inputs(graph_a, graph_b, text_a, text_b)
        partner_a = (
            self.text_projection(partner_text_a) if partner_text_a is not None else None
        )
        partner_b = (
            self.text_projection(partner_text_b) if partner_text_b is not None else None
        )
        return self.classify_encoded(
            encoded, partner_a, partner_b, return_details,
            reconstruct_nodes=reconstruct_nodes,
        )
