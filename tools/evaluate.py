"""Stage 3: evaluate a checkpoint.

    python -m tools.evaluate --checkpoint runs/convnext/best.pt --split test

Reports crop-level and document-level metrics. Thresholds are tuned on the
validation split and then applied unchanged to the test split, so the test
numbers involve no fitting of any kind.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run by path or with -m

import numpy as np
import torch
from torch.utils.data import DataLoader

from printpipe.config import EvalConfig
from printpipe.data import TileCrops, worker_init
from printpipe.labels import NUM_CLASSES, SHORT_NAMES
from printpipe.metrics import (
    aggregate_by_document,
    apply_temperature,
    expected_calibration_error,
    fit_temperature,
    predict,
    summarise,
    tune_thresholds,
)
from printpipe.models import MultiViewNet

from tools._cli import from_command_line


def _loader(cfg: EvalConfig, split: str) -> DataLoader:
    dataset = TileCrops(cfg.data, split, train=False, crops_per_tile=cfg.crops_per_tile)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        worker_init_fn=worker_init,
    )
    return loader


def main(cfg: EvalConfig | None = None) -> None:
    cfg = cfg or from_command_line(EvalConfig(), __doc__)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(cfg.checkpoint, map_location="cpu", weights_only=False)
    cfg.data.dual_view = checkpoint["dual_view"]
    model = MultiViewNet(
        checkpoint["model"], NUM_CLASSES, 2 if checkpoint["dual_view"] else 1,
        checkpoint["share_backbone"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    print(f"{checkpoint['model']} from step {checkpoint['step']}, dual_view={checkpoint['dual_view']}")

    def report(title, metrics):
        print(f"\n{title}")
        for key, value in metrics.items():
            print(f"  {key:18s} {value:.4f}")

    # Thresholds come from validation; the test split never influences them.
    # Crops and documents get their own, because pooling shrinks probabilities
    # toward the middle: a crop threshold of 0.95 almost never fires on a
    # document mean, which silently halves every score.
    validation_loader = _loader(cfg, cfg.tune_thresholds_on)
    validation = predict(model, validation_loader, device, cfg.tta)

    # Temperature scaling, fitted on validation. It divides the logits by a
    # learned per-class scalar, so it cannot reorder anything and AUC is
    # untouched -- it only makes the probability mean what it says. Per class
    # because the classes are differently imbalanced and so differently
    # over-confident.
    #
    # It has to be fitted *before* the thresholds below, not after. A
    # temperature of 3.6 pulls a probability most of the way back to 0.5, so
    # tuning thresholds on uncalibrated validation probabilities and then
    # applying them to calibrated test probabilities compares two different
    # scales. Thresholds are tuned in whatever space the test split is scored
    # in, which cost 0.011 document macro-F1 when it was the other way round.
    temperature = fit_temperature(
        validation["logits"], validation["targets"], validation["masks"]
    )
    print("temperature:", {n: round(float(t), 3) for n, t in zip(SHORT_NAMES, temperature)})
    if cfg.calibrate:
        validation["probabilities"] = apply_temperature(validation["logits"], temperature)

    pooled_val, pooled_val_targets = aggregate_by_document(
        validation["probabilities"], validation["targets"],
        validation["positions"], validation_loader.dataset.stems,
    )
    document_thresholds = tune_thresholds(pooled_val, pooled_val_targets)

    single_val = ~validation_loader.dataset.is_overprint[validation["positions"]]
    crop_thresholds = tune_thresholds(
        validation["probabilities"][single_val], validation["targets"][single_val]
    )
    show = lambda t: {n: round(float(v), 2) for n, v in zip(SHORT_NAMES, t)}
    print("thresholds  document:", show(document_thresholds), "\n            crop:    ", show(crop_thresholds))

    held_out = _loader(cfg, cfg.split)
    results = predict(model, held_out, device, cfg.tta)
    if cfg.calibrate:
        raw = results["probabilities"]
        results["probabilities"] = apply_temperature(results["logits"], temperature)
        before = expected_calibration_error(raw, results["targets"])
        after = expected_calibration_error(results["probabilities"], results["targets"])
        print(f"calibration (crop level):  ECE {before:.4f} -> {after:.4f}   "
              f"above 0.9: {(raw > 0.9).mean():.1%} -> {(results['probabilities'] > 0.9).mean():.1%}")

    # Persisted here, the moment the predictions exist, rather than at the end:
    # the two TTA passes above cost about half an hour, and no bug further down
    # should be able to throw them away. Logits are stored raw, with the fitted
    # temperature beside them, so an offline analysis can reproduce every number
    # this script prints -- and tune its own document thresholds on validation,
    # which any comparison of pooling operators has to do for itself.
    if cfg.dump:
        arrays = {"temperature": temperature}
        for name, predictions, loader in (
            ("val", validation, validation_loader),
            (cfg.split, results, held_out),
        ):
            crops = predictions["positions"]
            arrays.update({
                f"{name}_logits": predictions["logits"],
                f"{name}_targets": predictions["targets"],
                f"{name}_masks": predictions["masks"],
                # Cast out of pandas' object dtype. An object array forces
                # savez to pickle it, and np.load then refuses to read the
                # file back without allow_pickle.
                f"{name}_stems": loader.dataset.stems[crops].astype(str),
                f"{name}_is_overprint": loader.dataset.is_overprint[crops].astype(bool),
            })
        path = Path(cfg.dump)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
        print(f"wrote per-crop predictions for val and {cfg.split} to {path}")

    overprinted = held_out.dataset.is_overprint[results["positions"]]

    # Crop level only on single-process sheets. On an overprinted sheet the
    # uncertain positives are masked, so a crop-level score over those is
    # computed entirely from negatives and is structurally zero.
    single = ~overprinted
    report(
        f"crop level, single-process sheets ({int(single.sum())} crops)",
        summarise(results["probabilities"][single], results["targets"][single], crop_thresholds),
    )

    pooled, labels = aggregate_by_document(
        results["probabilities"], results["targets"],
        results["positions"], held_out.dataset.stems,
    )
    report(
        f"document level ({len(labels)} documents -- the forensic decision)",
        summarise(pooled, labels, document_thresholds),
    )

    # The overprint subset is only meaningful per document: that is the level
    # at which a two-process sheet is labelled correctly.
    stems = held_out.dataset.stems[results["positions"]]
    overprinted_docs = set(stems[overprinted])
    keep = [i for i, name in enumerate(sorted(set(stems))) if name in overprinted_docs]
    if keep:
        report(
            f"overprinted sheets only ({len(keep)} documents)",
            summarise(pooled[keep], labels[keep], document_thresholds),
        )


if __name__ == "__main__":
    main()
