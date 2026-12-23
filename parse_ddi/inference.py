"""Sequential evaluation with vectorized assembly of cached molecular graphs."""

import numpy as np
import torch
from torch_geometric.data import Data
from torch.utils.data import DataLoader


def test_loader(dataset, batch_size=256):
    rows = dataset.rows
    ids = list(dataset.graph_cache)
    mp = {key: i for i, key in enumerate(ids)}
    graphs = list(dataset.graph_cache.values())
    if not graphs:
        raise ValueError("Evaluation requires cached graphs")
    x = dict(
        pairs=np.array([[mp[r["drug_id_a"]], mp[r["drug_id_b"]]] for r in rows]),
        emb=torch.tensor(np.stack([dataset.embeddings[k] for k in ids])),
        target=torch.tensor([r["target"] for r in rows]),
        mask=torch.tensor([r["supervision_mask"] for r in rows]),
        nodes=torch.cat([g.x for g in graphs]),
        edges=torch.cat([g.edge_index for g in graphs], 1),
        nn=np.array([len(g.x) for g in graphs]),
        ne=np.array([g.edge_index.shape[1] for g in graphs]),
    )

    nn, ne = x["nn"], x["ne"]
    pos = [np.cumsum(k) - k for k in (nn, ne)]

    def graph(ids):
        n, e = nn[ids], ne[ids]
        offsets = n.cumsum() - n

        def order(cnt, base):
            return torch.from_numpy(
                np.arange(cnt.sum()) + np.repeat(base[ids] - (cnt.cumsum() - cnt), cnt)
            )

        nodes = x["nodes"].index_select(0, order(n, pos[0]))
        edges = x["edges"].index_select(1, order(e, pos[1])) + torch.from_numpy(
            np.repeat(offsets, e)
        )
        return Data(
            x=nodes,
            edge_index=edges,
            batch=torch.from_numpy(np.repeat(np.arange(len(ids)), n)),
        )

    def collate(i):
        a, b = x["pairs"][i].T
        j = torch.tensor(i)

        def text(ids):
            return x["emb"].index_select(0, torch.from_numpy(ids))

        return dict(
            graph_a=graph(a),
            graph_b=graph(b),
            text_a=text(a),
            text_b=text(b),
            target=x["target"].index_select(0, j),
            supervision_mask=x["mask"].index_select(0, j),
        )

    return DataLoader(range(len(rows)), batch_size=batch_size, collate_fn=collate)


@torch.inference_mode()
def predict(model, dataset, device="cpu"):
    model.eval()
    parts = []
    for batch in test_loader(dataset):
        inputs = [
            batch[k].to(device) for k in ("graph_a", "graph_b", "text_a", "text_b")
        ]
        parts.append(model(*inputs).cpu())
    return torch.cat(parts).numpy()
