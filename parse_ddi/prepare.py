"""Construct split-specific semantics from authorized profiles and frozen rows."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


def endpoints(folder, name, part):
    if name == "twosides":
        return pd.read_csv(
            folder / f"{part}_ddi.txt", sep="\t", header=None, usecols=[0, 1], dtype=str
        )
    frame = pd.read_csv(folder / f"{part}.csv")
    if name == "ryu_ddi":
        drugs = pd.read_csv(folder / "drug_smiles.csv")
        mapping = dict(zip(drugs.smiles, drugs.drug_id.astype(str)))
        return frame[["smiles_A", "smiles_B"]].apply(
            lambda col: col.map(mapping.__getitem__)
        )
    return frame[["drug_id_A", "drug_id_B"]].astype(str)


def prepare(root, name, setting):
    base = Path(root) / name
    folder = base / "splits" / setting
    profiles = json.loads((base / "semantic_profiles.json").read_text())
    train = set(endpoints(folder, name, "train").values.ravel())
    tw = name == "twosides"
    if tw:
        available = json.loads((base / "semantic_available.json").read_text())
        ids = sorted(k for k, flag in available.items() if flag)
        fit_ids = sorted(train.intersection(ids))
        output = {k: np.zeros(256, np.float32) for k in available}
    else:
        ids = sorted(profiles)
        fit_ids = sorted(train)
        output = {}
        source = folder / "original_test.csv"
        if source.exists():
            pairs = endpoints(folder, name, "original_test")
            keep = pairs.isin(train).sum(axis=1) == 2 - int(setting[1])
            corrected = pd.read_csv(source)[keep].reset_index(drop=True)
            target = folder / "test.csv"
            if target.exists():
                pd.testing.assert_frame_equal(pd.read_csv(target), corrected)
            else:
                corrected.to_csv(target, index=False)
        if not (
            endpoints(folder, name, "test").isin(train).sum(axis=1)
            == 2 - int(setting[1])
        ).all():
            raise ValueError("Unexpected test endpoints")

    def texts(keys):
        return [profiles[k]["text"] for k in keys]

    vectorizer = TfidfVectorizer(
        max_features=20000, ngram_range=(1, 2), min_df=1, max_df=1.0, lowercase=True
    )
    matrix = vectorizer.fit_transform(texts(fit_ids))
    width = min(256, *matrix.shape) if tw else 256
    svd = TruncatedSVD(n_components=width, random_state=33).fit(matrix)
    values = svd.transform(vectorizer.transform(texts(ids)))
    if not tw:
        values = values.astype(np.float32)
    values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
    padded = np.zeros((len(ids), 256), dtype=np.float32)
    padded[:, :width] = values
    output.update(zip(ids, padded))
    payload = dict(
        drug_id_to_embedding=output,
        embedding_dim=256,
        fit_ids=fit_ids,
        effective_dimension=width,
    )
    for key, obj in [
        ("semantic_embeddings", payload),
        ("tfidf", vectorizer),
        ("svd", svd),
    ]:
        with (folder / f"{key}.pkl").open("xb") as handle:
            pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["drugbank2025", "ryu_ddi", "twosides"])
    parser.add_argument("setting", choices=["S0", "S1", "S2"])
    parser.add_argument("--data-root", default="data")
    args = parser.parse_args()
    result = prepare(args.data_root, args.dataset, args.setting)
    print(len(result["fit_ids"]), result["effective_dimension"])
