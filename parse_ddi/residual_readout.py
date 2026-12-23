from __future__ import annotations

import torch
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import scatter


def partner_residual_readout(nodes: torch.Tensor, batch: torch.Tensor,
                             refinement: dict) -> tuple[torch.Tensor, dict]:
    """Combine node-derived and graph-level residual terms with mean pooling."""
    graph_self = global_mean_pool(nodes, batch)
    atom_counts = scatter(
        torch.ones_like(batch, dtype=nodes.dtype), batch, dim=0, reduce="sum"
    )
    lambda_effective = (
        refinement["lambda_graph"] + refinement["lambda_node"] / atom_counts
    )
    graph_pair = graph_self + lambda_effective[:, None] * refinement["residual_summary"]
    details = dict(refinement)
    details.update({
        "nodes_self": nodes,
        "graph_self": graph_self,
        "graph_pair": graph_pair,
        "lambda_eff": lambda_effective,
        "atom_counts": atom_counts,
    })
    return graph_pair, details
