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


def fit_temperature(
    logits: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray | None = None,
    steps: int = 300,
    bounds: tuple[float, float] = (0.25, 10.0),
) -> np.ndarray:
    """Per-class temperature that minimises NLL on held-out data.

    Temperature scaling divides the logits by a learned positive scalar before
    the sigmoid. It cannot change any ranking, so AUC and the tuned thresholds
    are untouched; it only makes the probability mean what it says. Per class
    rather than one global value, because the classes are differently
    imbalanced and so differently over-confident.

    `bounds` matters. A class whose supervised validation positives are thin
    -- Inkjet has had as few as 40, from one document -- lets the optimiser
    drive its temperature to infinity, which is just predicting the base rate
    for everything. Unbounded, it fitted 66320 and made calibration worse.
    Hitting a bound means the fit is degenerate, and is reported as such.
    """
    z = torch.from_numpy(logits).float()
    y = torch.from_numpy(targets).float()
    w = torch.ones_like(y) if mask is None else torch.from_numpy(mask).float()

    log_temperature = torch.zeros(logits.shape[1], requires_grad=True)
    optimiser = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=steps)

    def closure():
        optimiser.zero_grad()
        scaled = z / log_temperature.exp().clamp(min=1e-3)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(scaled, y, reduction="none")
        loss = loss.mul(w).sum() / w.sum().clamp(min=1.0)
        loss.backward()
        return loss

    optimiser.step(closure)
    fitted = log_temperature.detach().exp().numpy()
    clamped = np.clip(fitted, *bounds)
    if not np.allclose(fitted, clamped, rtol=1e-3):
        runaway = np.flatnonzero(~np.isclose(fitted, clamped, rtol=1e-3))
        print(
            f"  note: temperature hit its bounds for class index {runaway.tolist()} "
            f"(raw {np.round(fitted[runaway], 1).tolist()}); too few supervised "
            "validation positives to calibrate that class."
        )
    return clamped


def apply_temperature(logits: np.ndarray, temperature: np.ndarray) -> np.ndarray:
    """Logits to calibrated probabilities."""
    return 1.0 / (1.0 + np.exp(-logits / np.maximum(temperature, 1e-3)))


def expected_calibration_error(
    probabilities: np.ndarray, targets: np.ndarray, bins: int = 15
) -> float:
    """Mean gap between confidence and accuracy, over equal-width bins."""
    confidence = np.where(probabilities >= 0.5, probabilities, 1.0 - probabilities)
    correct = (probabilities >= 0.5) == (targets > 0.5)
    edges = np.linspace(0.5, 1.0, bins + 1)
    error, total = 0.0, confidence.size
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (confidence >= low) & (confidence < high if high < 1.0 else confidence <= 1.0)
        if inside.any():
            error += inside.sum() / total * abs(confidence[inside].mean() - correct[inside].mean())
    return float(error)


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
def predict(model, loader, device, use_tta: bool = False, amp: bool = False) -> dict[str, np.ndarray]:
    """Run the model over a loader, returning logits, probabilities and targets.

    `amp` defaults off here even though training uses it. bfloat16 keeps only
    8 mantissa bits, which quantises the output logits onto a grid of about
    5e-4 and collapses roughly a third of them onto duplicate values -- two
    classes then report the same confidence when they do not have one. The
    worst logit error measured against float32 was 0.44. Evaluation is a
    rounding error against training time, so it is not worth that.
    """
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
        outputs.append(logits.float().cpu().numpy())
        targets.append(label.numpy())
        masks.append(mask.numpy())
        positions.append(position.numpy())

    raw = np.concatenate(outputs)
    return {
        "logits": raw,
        "probabilities": 1.0 / (1.0 + np.exp(-raw)),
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
