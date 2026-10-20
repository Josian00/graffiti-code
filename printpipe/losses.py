"""Multi-label losses that respect the supervision mask.

Both losses take a per-element mask and average over supervised entries only,
so a class that this crop cannot honestly label contributes no gradient. See
`data.supervision_mask`.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def pos_weight(counts: np.ndarray, total: int, clip: float = 10.0) -> torch.Tensor:
    """`BCEWithLogitsLoss` pos_weight: negatives over positives, per class.

    The old formula was `sum(counts) / (num_classes * counts)`, which is a
    class-frequency ratio rather than the negative/positive ratio the argument
    is defined as.
    """
    counts = np.maximum(counts, 1.0)
    return torch.tensor(np.clip((total - counts) / counts, 1.0, clip), dtype=torch.float32)


def _masked_mean(loss: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return loss.mul(mask).sum() / mask.sum().clamp(min=1.0)


class MaskedBCE(nn.Module):
    """Weighted binary cross-entropy over the supervised entries."""

    def __init__(self, weights: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("weights", weights if weights is not None else torch.ones(1))

    def forward(self, logits, targets, mask):
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.weights, reduction="none"
        )
        return _masked_mean(loss, mask)


class MaskedAsymmetricLoss(nn.Module):
    """Asymmetric loss (Ridnik et al., 2021), masked.

    Most entries in a 4-class multi-label matrix are easy negatives. ASL
    down-weights them with a larger focusing exponent on the negative side and
    discards the most confident ones outright via `clip`, which in practice
    beats plain weighted BCE on imbalanced multi-label problems.
    """

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 0.0,
        clip: float = 0.05,
        weights: torch.Tensor | None = None,
    ):
        super().__init__()
        self.gamma_neg, self.gamma_pos, self.clip = gamma_neg, gamma_pos, clip
        # Per-class weight on the positive term, the same role `pos_weight`
        # plays for BCE. Without it the rarest class gets no help: gamma_neg
        # discounts easy negatives but does nothing to raise a rare positive.
        self.register_buffer("weights", torch.ones(1) if weights is None else weights)

    def forward(self, logits, targets, mask):
        positive = torch.sigmoid(logits)
        negative = (1.0 - positive + self.clip).clamp(max=1.0)

        loss = self.weights * targets * torch.log(positive.clamp(min=1e-8)) + (
            1 - targets
        ) * torch.log(negative.clamp(min=1e-8))
        with torch.no_grad():
            focus = positive * targets + (negative - self.clip).clamp(min=0.0) * (1 - targets)
            exponent = self.gamma_pos * targets + self.gamma_neg * (1 - targets)
            weight = (1 - focus) ** exponent
        return _masked_mean(-loss * weight, mask)


def build_loss(name: str, weights: torch.Tensor, cfg) -> nn.Module:
    if name == "bce":
        return MaskedBCE(weights)
    if name == "asl":
        return MaskedAsymmetricLoss(cfg.asl_gamma_neg, cfg.asl_gamma_pos, cfg.asl_clip, weights)
    raise KeyError(f"unknown loss {name!r}; use 'bce' or 'asl'")
