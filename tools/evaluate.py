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

import torch
from torch.utils.data import DataLoader

from printpipe.config import EvalConfig
from printpipe.data import TileCrops, worker_init
from printpipe.labels import NUM_CLASSES, SHORT_NAMES
from printpipe.metrics import aggregate_by_document, predict, summarise, tune_thresholds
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

    # Thresholds come from validation; the test split never influences them.
    validation = predict(model, _loader(cfg, cfg.tune_thresholds_on), device, cfg.tta)
    thresholds = tune_thresholds(
        validation["probabilities"], validation["targets"], validation["masks"]
    )
    print("thresholds:", {n: round(float(t), 2) for n, t in zip(SHORT_NAMES, thresholds)})

    held_out = _loader(cfg, cfg.split)
    results = predict(model, held_out, device, cfg.tta)

    crop = summarise(
        results["probabilities"], results["targets"], thresholds, results["masks"]
    )
    print(f"\ncrop level ({len(results['targets'])} crops, supervised entries only)")
    for key, value in crop.items():
        print(f"  {key:18s} {value:.4f}")

    pooled, labels = aggregate_by_document(
        results["probabilities"],
        results["targets"],
        results["positions"],
        held_out.dataset.stems,
    )
    document = summarise(pooled, labels, thresholds)
    print(f"\ndocument level ({len(labels)} documents -- the forensic decision)")
    for key, value in document.items():
        print(f"  {key:18s} {value:.4f}")

    overprinted = held_out.dataset.is_overprint[results["positions"]]
    if overprinted.any():
        subset = summarise(
            results["probabilities"][overprinted],
            results["targets"][overprinted],
            thresholds,
            results["masks"][overprinted],
        )
        print(f"\noverprinted sheets only ({int(overprinted.sum())} crops)")
        for key, value in subset.items():
            print(f"  {key:18s} {value:.4f}")


if __name__ == "__main__":
    main()
