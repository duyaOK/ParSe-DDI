from __future__ import annotations

import math
import random

import numpy as np
import torch
from sklearn.metrics import accuracy_score, average_precision_score


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move_batch(batch: dict, device: torch.device) -> dict:
    for key in (
        "graph_a", "graph_b", "text_a", "text_b", "target", "supervision_mask"
    ):
        batch[key] = batch[key].to(device)
    return batch


def train_batches(model, loader, optimizer, task, device: torch.device,
                  max_batches: int | None = None) -> dict:
    model.train()
    losses = []
    samples = 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(
            batch["graph_a"], batch["graph_b"], batch["text_a"], batch["text_b"]
        )
        loss = task.loss(logits, batch["target"], batch["supervision_mask"])
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        samples += int(logits.shape[0])
    if not losses:
        raise ValueError("Training loader produced no batches")
    return {"loss": float(np.mean(losses)), "batches": len(losses), "samples": samples}


@torch.no_grad()
def evaluate_batches(model, loader, task, device: torch.device,
                     max_batches: int | None = None) -> dict:
    model.eval()
    losses = []
    logits_parts = []
    target_parts = []
    mask_parts = []
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        batch = move_batch(batch, device)
        logits = model(
            batch["graph_a"], batch["graph_b"], batch["text_a"], batch["text_b"]
        )
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite evaluation logits")
        loss = task.loss(logits, batch["target"], batch["supervision_mask"])
        losses.append(float(loss))
        logits_parts.append(logits.cpu())
        target_parts.append(batch["target"].cpu())
        mask_parts.append(batch["supervision_mask"].cpu())
    if not losses:
        raise ValueError("Evaluation loader produced no batches")
    logits = torch.cat(logits_parts).numpy()
    targets = torch.cat(target_parts).numpy()
    result = {"loss": float(np.mean(losses)), "batches": len(losses),
              "samples": int(len(targets))}
    if task.name == "multiclass":
        result["accuracy"] = float(accuracy_score(targets, logits.argmax(axis=1)))
    else:
        masks = torch.cat(mask_parts).numpy().astype(bool)
        expanded = np.broadcast_to(targets[:, None], logits.shape)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        active_targets = expanded[masks]
        active_probabilities = probabilities[masks]
        result["micro_average_precision"] = (
            float(average_precision_score(active_targets, active_probabilities))
            if len(np.unique(active_targets)) > 1 else math.nan
        )
        result["accuracy"] = float(
            accuracy_score(active_targets, active_probabilities >= 0.5)
        )
    return result
