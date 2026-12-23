from __future__ import annotations

from pathlib import Path

import torch


def checkpoint_payload(model, optimizer=None, epoch: int = 0,
                       metadata: dict | None = None) -> dict:
    payload = {
        "model_state_dict": {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        },
        "epoch": int(epoch),
        "metadata": metadata or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    return payload


def load_checkpoint(model, checkpoint: str | Path, device="cpu") -> dict:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    state_dict = payload.get("model_state_dict", payload)
    result = model.load_state_dict(state_dict, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"Strict checkpoint load failed: missing={result.missing_keys}, "
            f"unexpected={result.unexpected_keys}"
        )
    return payload
