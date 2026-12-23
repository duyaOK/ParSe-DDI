from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .graphs import smiles_to_graph


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    setting: str
    task: str
    output_dim: int
    semantic_dim: int
    sizes: dict[str, int]
    fallback_count: int = 0


def _load_embeddings(path: Path) -> tuple[dict[str, np.ndarray], int]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    dimension = int(payload["embedding_dim"])
    embeddings = {
        str(key): np.asarray(value, dtype=np.float32)
        for key, value in payload["drug_id_to_embedding"].items()
    }
    if dimension != 256:
        raise ValueError("Expected 256 semantic channels")
    if any(value.shape != (dimension,) for value in embeddings.values()):
        raise ValueError(f"Invalid semantic embedding shape in {path}")
    if any(not np.isfinite(value).all() for value in embeddings.values()):
        raise ValueError(f"Non-finite semantic embedding in {path}")
    return embeddings, dimension


class PairDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        embeddings: dict[str, np.ndarray],
        semantic_dim: int,
        task: str,
        cache_graphs: bool = True,
    ) -> None:
        self.rows = rows
        self.embeddings = embeddings
        self.semantic_dim = semantic_dim
        self.task = task
        self.graph_cache = {}
        used = {str(row[key]) for row in rows for key in ("drug_id_a", "drug_id_b")}
        missing = sorted(used - set(embeddings))
        if missing:
            raise KeyError(f"Missing frozen semantic embeddings: {missing[:5]}")
        if cache_graphs:
            for row in rows:
                for side in ("a", "b"):
                    drug_id = str(row[f"drug_id_{side}"])
                    if drug_id not in self.graph_cache:
                        self.graph_cache[drug_id] = smiles_to_graph(
                            row[f"smiles_{side}"]
                        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        drug_a, drug_b = str(row["drug_id_a"]), str(row["drug_id_b"])
        target_dtype = torch.long if self.task == "multiclass" else torch.float32
        graph_a = (
            self.graph_cache[drug_a]
            if drug_a in self.graph_cache
            else smiles_to_graph(row["smiles_a"])
        )
        graph_b = (
            self.graph_cache[drug_b]
            if drug_b in self.graph_cache
            else smiles_to_graph(row["smiles_b"])
        )
        return {
            "graph_a": graph_a,
            "graph_b": graph_b,
            "text_a": torch.as_tensor(self.embeddings[drug_a], dtype=torch.float32),
            "text_b": torch.as_tensor(self.embeddings[drug_b], dtype=torch.float32),
            "target": torch.tensor(row["target"], dtype=target_dtype),
            "supervision_mask": torch.tensor(
                row.get("supervision_mask", 1.0), dtype=torch.float32
            ),
            "drug_id_a": drug_a,
            "drug_id_b": drug_b,
            "metadata": row.get("metadata", {}),
        }


def _semantic_availability(profile_path: Path) -> dict[str, bool]:
    profiles = json.loads(profile_path.read_text(encoding="utf-8"))
    return {
        str(drug_id): bool(profile["semantic_available"])
        for drug_id, profile in profiles.items()
    }


def _build_multiclass(
    root: Path, setting: str, cache_graphs: bool, dataset_name: str, partitions
) -> tuple[dict, DatasetInfo]:
    split = root / "splits" / setting
    embeddings, semantic_dim = _load_embeddings(
        root / "splits" / setting / "semantic_embeddings.pkl"
    )
    availability = _semantic_availability(root / "semantic_profiles.json")
    for key, available in availability.items():
        if not available and np.any(embeddings[key]):
            raise ValueError(f"Missing semantics must be zero for {key}")
    smiles_to_id = None
    if dataset_name == "ryu_ddi":
        smiles_path = split / "drug_smiles.csv"
        smiles_frame = pd.read_csv(smiles_path)
        smiles_to_id = dict(
            zip(smiles_frame.smiles.astype(str), smiles_frame.drug_id.astype(str))
        )
    parts = {}
    classes = 86 if dataset_name == "ryu_ddi" else 197
    for part in partitions:
        rows = []
        for record in pd.read_csv(split / f"{part}.csv").to_dict("records"):
            smiles_a, smiles_b = str(record["smiles_A"]), str(record["smiles_B"])
            if dataset_name == "ryu_ddi":
                drug_a, drug_b = smiles_to_id[smiles_a], smiles_to_id[smiles_b]
            else:
                drug_a, drug_b = str(record["drug_id_A"]), str(record["drug_id_B"])
            label = int(record["label"])
            if not 0 <= label < classes:
                raise ValueError("Label outside the frozen class range")
            rows.append(
                {
                    "drug_id_a": drug_a,
                    "drug_id_b": drug_b,
                    "smiles_a": smiles_a,
                    "smiles_b": smiles_b,
                    "target": label,
                    "supervision_mask": 1.0,
                    "metadata": {
                        "part": part,
                        "semantic_available_a": availability[drug_a],
                        "semantic_available_b": availability[drug_b],
                    },
                }
            )
        parts[part] = PairDataset(
            rows, embeddings, semantic_dim, "multiclass", cache_graphs
        )
    return parts, DatasetInfo(
        dataset_name,
        setting,
        "multiclass",
        classes,
        semantic_dim,
        {part: len(dataset) for part, dataset in parts.items()},
    )


def _parse_twosides(path: Path, id_to_drug: dict, availability: dict) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 4:
                raise ValueError(f"{path}:{line_number}: expected four columns")
            drug_a, drug_b, mask_text, flag_text = fields
            mask = [int(value) for value in mask_text.split(",")]
            flag = int(flag_text)
            if len(mask) != 200 or any(value not in {0, 1} for value in mask):
                raise ValueError(f"{path}:{line_number}: invalid 200-relation mask")
            if flag not in {0, 1}:
                raise ValueError(f"{path}:{line_number}: invalid label flag")
            rows.append(
                {
                    "drug_id_a": drug_a,
                    "drug_id_b": drug_b,
                    "smiles_a": id_to_drug[drug_a]["smiles"],
                    "smiles_b": id_to_drug[drug_b]["smiles"],
                    "target": flag,
                    "supervision_mask": mask,
                    "metadata": {
                        "semantic_available_a": bool(availability[drug_a]),
                        "semantic_available_b": bool(availability[drug_b]),
                        "line": line_number,
                    },
                }
            )
    return rows


def _build_twosides(
    root: Path, setting: str, cache_graphs: bool, partitions
) -> tuple[dict, DatasetInfo]:
    embeddings, semantic_dim = _load_embeddings(
        root / "splits" / setting / "semantic_embeddings.pkl"
    )
    availability = json.loads((root / "semantic_available.json").read_text())
    id_to_drug = {
        str(key): value
        for key, value in json.loads((root / "id2drug.json").read_text()).items()
    }
    for drug_id, available in availability.items():
        if not available and np.any(embeddings[drug_id] != 0.0):
            raise ValueError(
                f"Missing TWOSIDES semantics must be explicit zero: {drug_id}"
            )
    parts = {}
    for part in partitions:
        rows = _parse_twosides(
            root / "splits" / setting / f"{part}_ddi.txt", id_to_drug, availability
        )
        parts[part] = PairDataset(
            rows, embeddings, semantic_dim, "masked_multilabel", cache_graphs
        )
    return parts, DatasetInfo(
        "twosides",
        setting,
        "masked_multilabel",
        200,
        semantic_dim,
        {part: len(dataset) for part, dataset in parts.items()},
    )


def build_dataset(
    name: str,
    setting: str,
    data_root: str | Path | None = None,
    cache_graphs: bool = True,
    partitions=("train", "valid", "test"),
) -> tuple[dict, DatasetInfo]:
    setting = setting.upper()
    if setting not in {"S0", "S1", "S2"}:
        raise ValueError(f"Unknown setting: {setting}")
    root = (
        Path(data_root) if data_root else Path(__file__).resolve().parents[2] / "data"
    )
    if name == "ryu_ddi":
        return _build_multiclass(root / name, setting, cache_graphs, name, partitions)
    if name == "drugbank2025":
        return _build_multiclass(root / name, setting, cache_graphs, name, partitions)
    if name == "twosides":
        return _build_twosides(root / name, setting, cache_graphs, partitions)
    raise KeyError(f"Unknown dataset: {name}")
