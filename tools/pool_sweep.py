"""Compare parameter-free pooling operators at document level.

`aggregate_by_document` averages the per-crop probabilities. That is one choice
among several, and it is worth knowing how much of the available gain it
already captures before fitting a learned pooling head: attention-based MIL
gets one training example per document -- 79 of them, from 15 printer/substrate
groups -- whereas a top-k pool costs nothing and tests the same hypothesis,
that a few informative crops should decide the sheet rather than all of them
equally.

Protocol, per operator: pool the validation crops, tune per-class document
thresholds on them, pool the test crops, apply those thresholds unchanged.
Each operator gets its own thresholds, which is the only fair comparison -- a
maximum pool's probabilities sit far higher than a mean pool's, so thresholds
tuned for one say nothing about the other. Document AUC is reported beside
them because it needs no threshold at all, and is therefore the number to
read first.

    python tools/pool_sweep.py runs/convnext_v2/predictions_test.npz
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run by path or with -m

import numpy as np

from printpipe.labels import SHORT_NAMES
from printpipe.metrics import mean_auc, summarise, tune_thresholds

CURRENT = "mean of probabilities"  # what the pipeline does today


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


# Each operator maps one document's per-crop logits, shape (crops, classes),
# to one probability per class.


def mean_probability(z: np.ndarray) -> np.ndarray:
    return _sigmoid(z).mean(0)


def mean_logit(z: np.ndarray) -> np.ndarray:
    """Averaging before the sigmoid rather than after.

    Not the same operator: the sigmoid is convex below zero and concave above,
    so a handful of saturated crops drag the probability mean much further than
    they drag the logit mean. Measured logits on this model reach 23.
    """
    return _sigmoid(z.mean(0))


def maximum(z: np.ndarray) -> np.ndarray:
    return _sigmoid(z.max(0))


def noisy_or(z: np.ndarray) -> np.ndarray:
    """P(present anywhere), under independence.

    This is the generative story behind a presence label: the process is on the
    sheet if it is in any crop at all. It is the theoretically right pool for
    this labelling, and in practice it saturates -- 160 crops each contributing
    a little give a product that collapses to 1 -- which is what the top-k
    variant below is for.
    """
    return 1.0 - np.prod(1.0 - _sigmoid(z), axis=0)


def top_k_mean(k: int):
    def pool(z: np.ndarray) -> np.ndarray:
        taken = min(k, z.shape[0])
        return _sigmoid(np.sort(z, axis=0)[-taken:].mean(0))

    return pool


def top_k_noisy_or(k: int):
    def pool(z: np.ndarray) -> np.ndarray:
        taken = min(k, z.shape[0])
        return 1.0 - np.prod(1.0 - np.sort(_sigmoid(z), axis=0)[-taken:], axis=0)

    return pool


def quantile(q: float):
    return lambda z: _sigmoid(np.quantile(z, q, axis=0))


def log_sum_exp(sharpness: float):
    """A smooth mean-to-maximum continuum: mean as sharpness -> 0, max as it grows.

    Worth sweeping because it says *where* on that continuum the best operator
    sits, which is the one number a learned attention pool would be estimating.
    """

    def pool(z: np.ndarray) -> np.ndarray:
        high = z.max(0)
        return _sigmoid(high + np.log(np.exp(sharpness * (z - high)).mean(0)) / sharpness)

    return pool


OPERATORS: list[tuple[str, object]] = [
    (CURRENT, mean_probability),
    ("mean of logits", mean_logit),
    ("maximum", maximum),
    ("noisy-or", noisy_or),
    *[(f"top-{k} mean", top_k_mean(k)) for k in (1, 2, 4, 8, 16, 32)],
    *[(f"top-{k} noisy-or", top_k_noisy_or(k)) for k in (2, 4, 8)],
    *[(f"quantile {q:g}", quantile(q)) for q in (0.5, 0.75, 0.9, 0.95)],
    *[(f"log-sum-exp r={r:g}", log_sum_exp(r)) for r in (0.5, 1.0, 2.0, 4.0)],
]


def pool_documents(logits, targets, stems, pool) -> tuple[np.ndarray, np.ndarray]:
    """One row per document. The document label is reliable where a crop's is not."""
    names = np.unique(stems)
    pooled = np.stack([pool(logits[stems == name]) for name in names])
    labels = np.stack([targets[stems == name][0] for name in names])
    return pooled, labels


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/convnext_v2/predictions_test.npz")
    data = np.load(path)
    splits = {key.split("_", 1)[0] for key in data.files if key.endswith("_logits")}
    held_out = sorted(splits - {"val"})[0]
    temperature = data["temperature"]

    # The same temperature the pipeline applies. It cannot reorder crops within
    # a class, but pooling is nonlinear, so it does move the document scores.
    def split(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return data[f"{name}_logits"] / temperature, data[f"{name}_targets"], data[f"{name}_stems"]

    val_logits, val_targets, val_stems = split("val")
    test_logits, test_targets, test_stems = split(held_out)
    print(
        f"{path.name}: {len(np.unique(val_stems))} val documents from {len(val_stems)} crops, "
        f"{len(np.unique(test_stems))} {held_out} documents from {len(test_stems)} crops"
    )

    rows = []
    for name, pool in OPERATORS:
        tuned = tune_thresholds(*pool_documents(val_logits, val_targets, val_stems, pool))
        pooled, labels = pool_documents(test_logits, test_targets, test_stems, pool)
        scores = summarise(pooled, labels, tuned)
        rows.append((name, mean_auc(pooled, labels), scores))

    best = max(row[2]["macro_f1"] for row in rows)
    print(f"\n{'operator':24s} {'doc AUC':>8s} {'macro-F1':>9s} {'weighted-F1':>12s}")
    for name, auc, scores in sorted(rows, key=lambda row: -row[2]["macro_f1"]):
        mark = " <- current" if name == CURRENT else (" *" if scores["macro_f1"] == best else "")
        print(f"{name:24s} {auc:8.4f} {scores['macro_f1']:9.4f} {scores['weighted_f1']:12.4f}{mark}")

    # Per class for the two that matter: a macro average over four classes can
    # improve while the rare class it is meant to help gets worse.
    print()
    detail = [row for row in rows if row[0] == CURRENT]
    winner = max(rows, key=lambda row: row[2]["macro_f1"])
    if winner[0] != CURRENT:
        detail.append(winner)
    for name, _, scores in detail:
        per_class = "  ".join(f"{n} {scores[f'f1/{n}']:.3f}" for n in SHORT_NAMES)
        print(f"{name:24s} {per_class}")


if __name__ == "__main__":
    main()
