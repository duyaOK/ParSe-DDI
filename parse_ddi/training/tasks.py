from __future__ import annotations

import torch
import torch.nn.functional as functional


class MulticlassTask:
    name = "multiclass"

    def loss(self, logits: torch.Tensor, target: torch.Tensor,
             supervision_mask: torch.Tensor) -> torch.Tensor:
        return functional.cross_entropy(logits, target.long())

    def predict(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.argmax(dim=1)


class MaskedMultilabelTask:
    name = "masked_multilabel"

    def loss(self, logits: torch.Tensor, target: torch.Tensor,
             supervision_mask: torch.Tensor) -> torch.Tensor:
        expanded_target = target[:, None].expand_as(logits).float()
        losses = functional.binary_cross_entropy_with_logits(
            logits, expanded_target, reduction="none"
        )
        active = supervision_mask.bool()
        if not active.any():
            raise ValueError("Batch has no supervised TWOSIDES relation")
        return losses[active].mean()

    def predict(self, logits: torch.Tensor) -> torch.Tensor:
        return (torch.sigmoid(logits) >= 0.5).long()


def build_task(name: str):
    if name == "multiclass":
        return MulticlassTask()
    if name == "masked_multilabel":
        return MaskedMultilabelTask()
    raise KeyError(name)
