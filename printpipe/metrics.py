"""Multi-label metrics, threshold tuning, TTA and document-level aggregation.

The metric the old training loop optimised was `MulticlassF1Score` fed
multi-hot `(B, 4)` tensors. torchmetrics then reads the *values* 0 and 1 as
class indices, so classes 2 and 3 get no support and drop out of the macro
average entirely:

    MulticlassF1 per-class: [0.915, 0.880, 0.0, 0.0]   <- what was measured
    MultilabelF1 per-class: [0.884, 0.876, 0.905, 0.857]

That reads ~0.002-0.02 high and is biased toward the easy "label is absent"
decisions -- and it was what drove early stopping and the LR scheduler.
"""

from __future__ import annotations

import numpy as np
import torch

from .labels import SHORT_NAMES


def f1_per_class(
    probabilities: np.ndarray,
    targets: np.ndarray,
    thresholds: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Per-class F1 over the supervised entries."""
    predicted = probabilities >= thresholds
    actual = targets > 0.5
    keep = np.ones_like(actual) if mask is None else mask > 0.5

    true_positive = (predicted & actual & keep).sum(0)
    false_positive = (predicted & ~actual & keep).sum(0)
    false_negative = (~predicted & actual & keep).sum(0)
    denominator = 2 * true_positive + false_positive + false_negative
    return np.where(denominator > 0, 2 * true_positive / np.maximum(denominator, 1), 0.0)


def summarise(
    probabilities: np.ndarray,
    targets: np.ndarray,
    thresholds: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Macro and support-weighted F1, plus per-class F1 under short names."""
    per_class = f1_per_class(probabilities, targets, thresholds, mask)
    support = ((targets > 0.5) & (np.ones_like(targets, bool) if mask is None else mask > 0.5)).sum(0)
    weighted = float((per_class * support).sum() / max(support.sum(), 1))
    return {
        "macro_f1": float(per_class.mean()),
        "weighted_f1": weighted,
        **{f"f1/{name}": float(value) for name, value in zip(SHORT_NAMES, per_class)},
    }


def mean_auc(probabilities: np.ndarray, targets: np.ndarray) -> float:
    """Mean per-class ROC AUC, skipping classes that are all one label.

    Used for model selection because it needs no threshold. A thresholded F1
    over a class with five positive documents can only land on a handful of
    values -- 0.75, 0.67, 0.57, 0.40 -- so it lurches by 0.2 when a single
    document flips, and early stopping ends up chasing that rather than the
    model. AUC ranks instead of thresholding, so it degrades gracefully.
    """
    from sklearn.metrics import roc_auc_score

    scores = [
        roc_auc_score(targets[:, i] > 0.5, probabilities[:, i])
        for i in range(targets.shape[1])
        if 0 < (targets[:, i] > 0.5).sum() < len(targets)
    ]
    return float(np.mean(scores)) if scores else 0.0


def tune_thresholds(
    probabilities: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray | None = None,
    grid: np.ndarray | None = None,
) -> np.ndarray:
    """Per-class decision thresholds that maximise F1 on this set.

    A fixed 0.5 is only optimal when the classes are balanced and the model is
    calibrated; neither holds here.
    """
    grid = np.linspace(0.05, 0.95, 91) if grid is None else grid
    best = np.full(targets.shape[1], 0.5)
    for index in range(targets.shape[1]):
        scores = [
            f1_per_class(
                probabilities[:, [index]],
                targets[:, [index]],
                np.array([value]),
                None if mask is None else mask[:, [index]],
            )[0]
            for value in grid
        ]
        best[index] = float(grid[int(np.argmax(scores))])
    return best


@torch.no_grad()
def predict(model, loader, device, use_tta: bool = False, amp: bool = True) -> dict[str, np.ndarray]:
    """Run the model over a loader, returning probabilities, targets and masks."""
    from .augment import apply_dihedral  # local import keeps the metric module light

    model.eval()
    outputs, targets, masks, positions = [], [], [], []
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda")

    for views, label, mask, position in loader:
        views = views.to(device, non_blocking=True)
        with autocast:
            if use_tta:
                # The 8 dihedral symmetries are lossless, so averaging over them
                # adds information without distorting the microstructure.
                logits = torch.stack(
                    [model(apply_dihedral(views, k)) for k in range(8)]
                ).mean(0)
            else:
                logits = model(views)
        outputs.append(torch.sigmoid(logits.float()).cpu().numpy())
        targets.append(label.numpy())
        masks.append(mask.numpy())
        positions.append(position.numpy())

    return {
        "probabilities": np.concatenate(outputs),
        "targets": np.concatenate(targets),
        "masks": np.concatenate(masks),
        "positions": np.concatenate(positions),
    }


def aggregate_by_document(
    probabilities: np.ndarray,
    targets: np.ndarray,
    positions: np.ndarray,
    stems: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Average crop probabilities within each source document.

    This is the decision a forensic examiner actually makes -- the sheet, not a
    2.37 mm square of it -- and the document label is reliable even where the
    per-crop label is not.
    """
    document = stems[positions]
    unique = np.unique(document)
    pooled = np.stack([probabilities[document == name].mean(0) for name in unique])
    labels = np.stack([targets[document == name][0] for name in unique])
    return pooled, labels


def format_report(title: str, metrics: dict[str, float]) -> str:
    body = "  ".join(f"{key.split('/')[-1]} {value:.4f}" for key, value in metrics.items())
    return f"{title:22s} {body}"


__all__ = [
    "aggregate_by_document",
    "f1_per_class",
    "format_report",
    "predict",
    "summarise",
    "tune_thresholds",
]
