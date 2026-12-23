from __future__ import annotations

import json
from pathlib import Path

import torch
import yaml
from torch_geometric.loader import DataLoader

from ..inference import predict
from ..data import build_dataset
from ..metrics import score
from ..model import ParSeDDI

from .checkpoints import checkpoint_payload, load_checkpoint
from .engine import evaluate_batches, seed_everything, train_batches
from .tasks import build_task


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(dataset: str) -> dict:
    path = PROJECT_ROOT / "configs" / f"{dataset}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def build_model(config):
    opt = config["model"]
    model = ParSeDDI(
        num_classes=config["classes"],
        head_hidden_dim=opt["head_hidden"],
        dropout=opt["head_dropout"],
        direct_text_dropout=opt["direct_semantic_dropout"],
        attention_temperature=opt["attention_temperature"],
    )
    model.text_projection.net[2].p = opt["projection_dropout"]
    return model


def build_runtime(
    dataset: str, setting: str, seed: int, device: str, data_root=None
):
    config = load_config(dataset)
    seed_everything(seed)
    datasets, info = build_dataset(dataset, setting, data_root)
    size = int(config["training"]["batch_size"])
    generator = torch.Generator().manual_seed(seed)
    loaders = {
        part: DataLoader(
            split,
            batch_size=size,
            shuffle=part == "train",
            num_workers=0,
            generator=generator if part == "train" else None,
        )
        for part, split in datasets.items()
    }
    resolved_device = torch.device(device)
    model = build_model(config).to(resolved_device)
    task = build_task(info.task)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    return config, info, loaders, model, task, optimizer, resolved_device


def train(
    dataset: str,
    setting: str,
    seed: int,
    device: str,
    output_dir: str | Path,
    epochs: int | None = None,
    data_root=None,
) -> dict:
    config, info, loaders, model, task, optimizer, resolved_device = build_runtime(
        dataset, setting, seed, device, data_root
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    maximum_epochs = int(epochs or config["training"]["epochs"])
    best_score = float("-inf")
    best_epoch = 0
    stale = 0
    schedule = config["training"]["scheduler"]
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=schedule["mode"],
            factor=schedule["factor"],
            patience=schedule["patience"],
        )
        if schedule
        else None
    )
    history = []
    for epoch in range(1, maximum_epochs + 1):
        train_result = train_batches(
            model, loaders["train"], optimizer, task, resolved_device
        )
        valid_result = evaluate_batches(model, loaders["valid"], task, resolved_device)
        score = (
            valid_result["accuracy"]
            if info.task == "multiclass"
            else valid_result["micro_average_precision"]
        )
        history.append({"epoch": epoch, "train": train_result, "valid": valid_result})
        if scheduler:
            scheduler.step(score)
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            torch.save(
                checkpoint_payload(
                    model,
                    optimizer,
                    epoch,
                    {"dataset": dataset, "setting": setting, "seed": seed},
                ),
                output / "best.pt",
            )
        else:
            stale += 1
        if stale >= int(config["training"]["patience"]):
            break
    load_checkpoint(model, output / "best.pt", resolved_device)
    test_result = test_scores(model, loaders["test"].dataset, resolved_device)
    result = {
        "dataset": dataset,
        "setting": setting,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_validation_score": best_score,
        "test": test_result,
        "history": history,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def test_scores(model, dataset, device):
    import numpy as np

    logits = predict(model, dataset, device)
    y = np.array([row["target"] for row in dataset.rows])
    mask = (
        None
        if dataset.task == "multiclass"
        else np.array([row["supervision_mask"] for row in dataset.rows])
    )
    return dict(rows=len(y), **score(y, logits, mask))
