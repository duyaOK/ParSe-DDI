"""An entirely synthetic CPU example with one optimizer step per task."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from parse_ddi.prepare import prepare
from parse_ddi.training.runner import train


def generate(root, dataset):
    base = root / dataset
    folder = base / "splits/S0"
    folder.mkdir(parents=True)
    tw = dataset == "twosides"
    ids = [str(i) for i in range(12 if tw else 260)]
    smiles = ["C" * (i % 12 + 1) + "O" * (i // 12 + 1) for i in range(len(ids))]
    profiles = {
        k: dict(text=f"synthetic feature{k} group{int(k) % 7}", semantic_available=True)
        for k in ids
    }
    if tw:
        profiles["0"] = dict(text="", semantic_available=False)
        mapping = {k: dict(smiles=smiles[i]) for i, k in enumerate(ids)}
        (base / "id2drug.json").write_text(json.dumps(mapping))
        (base / "semantic_available.json").write_text(
            json.dumps({k: k != "0" for k in ids})
        )
    (base / "semantic_profiles.json").write_text(json.dumps(profiles))
    pd.DataFrame(dict(drug_id=ids, smiles=smiles)).to_csv(
        folder / "drug_smiles.csv", index=False
    )
    for offset, part in enumerate(("train", "valid", "test"), 1):
        if tw:
            mask = ",".join(["1"] * 100 + ["0"] * 100)
            lines = [f"{i}\t{(i + offset) % 12}\t{mask}\t{i % 2}\n" for i in range(12)]
            (folder / f"{part}_ddi.txt").write_text("".join(lines))
        else:
            pairs = [(i, (i + offset) % 260) for i in range(0, 260, 2)]
            pd.DataFrame(
                [
                    dict(
                        drug_id_A=i,
                        drug_id_B=j,
                        smiles_A=smiles[i],
                        smiles_B=smiles[j],
                        label=i // 2 % 4,
                    )
                    for i, j in pairs
                ]
            ).to_csv(folder / f"{part}.csv", index=False)
    data = prepare(root, dataset, "S0")
    if tw:
        assert not np.any(data["drug_id_to_embedding"]["0"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for dataset in ("ryu_ddi", "drugbank2025", "twosides"):
            generate(root, dataset)
            result = train(
                dataset,
                "S0",
                33,
                "cpu",
                root / "run" / dataset,
                epochs=1,
                data_root=root,
            )
            assert result["history"][0]["train"]["batches"] == 1
            print("Synthetic", dataset, result["test"])
