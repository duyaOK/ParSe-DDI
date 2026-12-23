from __future__ import annotations

import torch


def fuse_drug(graph_view: torch.Tensor, semantic_view: torch.Tensor) -> torch.Tensor:
    return torch.cat([graph_view, semantic_view], dim=-1)


def fuse_pair(drug_a: torch.Tensor, drug_b: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        [drug_a, drug_b, torch.abs(drug_a - drug_b), drug_a * drug_b], dim=-1
    )
