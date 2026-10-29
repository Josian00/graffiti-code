"""The training loop.

Resource notes, because the old loop left most of the GPU idle:

* `num_workers=1` on a 12-thread machine capped the pipeline at ~130 crops/s
  while one thread alone can produce ~190. The GPU was waiting on the loader.
* No mixed precision, although this card supports bfloat16.
* `ReduceLROnPlateau` was stepped on the *training* F1 from inside the training
  loop. Training F1 rises monotonically, so the learning rate never moved.
* Early stopping and checkpointing ran on the test set.

Training here is step-based: once crops are cut on the fly, an "epoch" is an
arbitrary number of draws, so the budget is `max_steps` with early stopping on
validation macro-F1 and a wall-clock cap.
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .config import TrainConfig
from .data import TileCrops, class_counts, worker_init
from .losses import build_loss, pos_weight
from .metrics import (
    aggregate_by_document,
    format_report,
    mean_auc,
    predict,
    summarise,
    tune_thresholds,
)
from .models import CONVOLUTIONAL, MultiViewNet
from .labels import NUM_CLASSES


class ExponentialMovingAverage:
    """Shadow weights that track the model. Cheap, and it steadies early stopping."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for parameter in self.shadow.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for shadow, live in zip(self.shadow.state_dict().values(), model.state_dict().values()):
            if shadow.dtype.is_floating_point:
                shadow.mul_(self.decay).add_(live.detach(), alpha=1.0 - self.decay)
            else:
                shadow.copy_(live)


LAYER_BANDS = 12  # depth bands for layer-wise decay, regardless of backbone


def parameter_groups(model: MultiViewNet, cfg: TrainConfig) -> list[dict]:
    """Layer-wise learning-rate decay, with a faster head.

    Parameters come out of the module tree shallow-to-deep, so their position
    is a good proxy for depth. They are binned into `LAYER_BANDS` bands and the
    decay is applied per band, *not* per parameter: a backbone has a few hundred
    parameters, and `0.75 ** 299` would freeze everything below the last block.
    The head is freshly initialised and gets `head_lr_multiplier` times the
    base rate.
    """
    head = {id(p) for p in model.head_parameters()}
    body = [p for p in model.parameters() if id(p) not in head and p.requires_grad]

    groups = [{"params": model.head_parameters(), "lr": cfg.lr * cfg.head_lr_multiplier}]
    if cfg.layer_decay <= 0 or not body:
        groups.append({"params": body, "lr": cfg.lr})
        return groups

    bands: list[list] = [[] for _ in range(LAYER_BANDS)]
    for index, parameter in enumerate(body):
        bands[index * LAYER_BANDS // len(body)].append(parameter)

    for depth, parameters in enumerate(bands):
        if parameters:
            scale = cfg.layer_decay ** (LAYER_BANDS - 1 - depth)
            groups.append({"params": parameters, "lr": cfg.lr * scale})
    return groups


def cosine_with_warmup(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return (step + 1) / max(cfg.warmup_steps, 1)
    progress = (step - cfg.warmup_steps) / max(cfg.max_steps - cfg.warmup_steps, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def build_loaders(cfg: TrainConfig) -> tuple[DataLoader, DataLoader]:
    shared = dict(
        num_workers=cfg.num_workers,
        pin_memory=True,
        worker_init_fn=worker_init,
        persistent_workers=cfg.num_workers > 0,
        prefetch_factor=cfg.prefetch_factor if cfg.num_workers > 0 else None,
    )
    train = DataLoader(
        TileCrops(cfg.data, "train", train=True),
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
        **shared,
    )
    validation = DataLoader(
        TileCrops(cfg.data, "val", train=False, crops_per_tile=2, seed=cfg.seed),
        batch_size=cfg.batch_size * 2,
        shuffle=False,
        **shared,
    )
    return train, validation


def train(cfg: TrainConfig) -> Path:
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, validation_loader = build_loaders(cfg)
    num_views = 2 if cfg.data.dual_view else 1
    model = MultiViewNet(
        cfg.model,
        NUM_CLASSES,
        num_views,
        cfg.share_backbone,
        channels_last=cfg.channels_last and cfg.model in CONVOLUTIONAL,
    ).to(device)

    counts = class_counts(cfg.data, "train")
    weights = pos_weight(
        counts,
        int(len(train_loader.dataset)),
        cfg.pos_weight_clip,
        overprint_p=cfg.data.overprint_p,
        power=cfg.pos_weight_power,
    ).to(device)
    loss_fn = build_loss(cfg.loss, weights, cfg).to(device)
    print(f"class positives {counts.tolist()}  pos_weight {weights.tolist()}", flush=True)

    optimizer = torch.optim.AdamW(parameter_groups(model, cfg), weight_decay=cfg.weight_decay)
    base_rates = [group["lr"] for group in optimizer.param_groups]
    # Built before compiling: the shadow copy stays a plain module, so it can be
    # evaluated and saved without the compile wrapper's key prefixes.
    ema = ExponentialMovingAverage(model, cfg.ema_decay) if cfg.ema_decay > 0 else None
    if cfg.compile_model:
        model = torch.compile(model)
    writer = SummaryWriter(log_dir=str(out_dir / "tb"))
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.amp and device.type == "cuda")

    best, best_step, stale, step = -1.0, 0, 0, 0
    started = time.time()
    progress = tqdm(total=cfg.max_steps, desc="training", unit="step")
    stop = False
    model.train()

    while not stop:
        for views, labels, mask, _ in train_loader:
            scale = cosine_with_warmup(step, cfg)
            for group, base in zip(optimizer.param_groups, base_rates):
                group["lr"] = base * scale

            views = views.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            with autocast:
                loss = loss_fn(model(views), labels, mask)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)

            step += 1
            progress.update(1)
            if step % 50 == 0:
                writer.add_scalar("loss/train", loss.item(), step)
                writer.add_scalar("lr", optimizer.param_groups[0]["lr"], step)

            if step % cfg.eval_every == 0 or step >= cfg.max_steps:
                scored = ema.shadow if ema is not None else model
                metrics = evaluate(scored, validation_loader, device, cfg)
                model.train()  # `evaluate` leaves whatever it scored in eval mode
                for key, value in metrics.items():
                    writer.add_scalar(f"val/{key}", value, step)
                progress.write(format_report(f"step {step}", metrics))

                score = metrics[cfg.select_on]
                if score > best + cfg.min_delta:
                    best, best_step, stale = score, step, 0
                    save(out_dir / "best.pt", scored, cfg, metrics, step)
                else:
                    stale += 1
                # Kept so a run that peaks early can be compared against where
                # it actually ended, rather than only against its own best.
                save(out_dir / "last.pt", scored, cfg, metrics, step)

                elapsed = (time.time() - started) / 3600
                if stale >= cfg.patience_evals:
                    progress.write(f"stopping: no gain for {stale} evaluations")
                    stop = True
                elif elapsed >= cfg.max_hours:
                    progress.write(f"stopping: wall-clock limit ({elapsed:.1f} h)")
                    stop = True
                elif step >= cfg.max_steps:
                    stop = True
                if stop:
                    break

    progress.close()
    writer.close()
    print(f"best val {cfg.select_on} {best:.4f} at step {best_step}", flush=True)
    return out_dir / "best.pt"


@torch.no_grad()
def evaluate(model, loader, device, cfg: TrainConfig) -> dict[str, float]:
    """Validation metrics. `macro_f1` -- what selection uses -- is per document.

    Selecting on the crop-level score does not work on this split. Overprinted
    sheets are held out to validation and test, and their uncertain positives
    are masked, so the only supervised crop-level positives come from the
    handful of single-process validation sheets: 40 Inkjet positives from one
    document, against 1800 negatives. Macro-F1 over that is noise.

    Pooling each document's crops restores full support (every document has a
    reliable label) and is the decision an examiner actually makes. Thresholds
    are tuned on the pooled probabilities, not on crop ones -- pooling shrinks
    probabilities toward the middle, so a crop threshold applied to a document
    mean barely ever fires.

    A crop-level score is still reported, restricted to single-process sheets
    where every class is genuinely supervised.
    """
    # bfloat16 here, float32 in tools/evaluate.py. Selection is by AUC, which
    # is a ranking, so bfloat16's ~5e-4 logit grid cannot affect it -- whereas
    # float32 at the evaluation batch shape is one cudnn.benchmark away from
    # an exhaustive algorithm search near the 8 GB limit, which hung a run for
    # an hour. Precise probabilities are the reporting tool's job.
    predictions = predict(model, loader, device, use_tta=False, amp=cfg.amp)
    probabilities, targets = predictions["probabilities"], predictions["targets"]
    positions = predictions["positions"]

    pooled, pooled_targets = aggregate_by_document(
        probabilities, targets, positions, loader.dataset.stems
    )
    document = summarise(pooled, pooled_targets, tune_thresholds(pooled, pooled_targets))

    metrics = {
        "auc": mean_auc(pooled, pooled_targets),
        "macro_f1": document["macro_f1"],
        "weighted_f1": document["weighted_f1"],
    }
    metrics.update({f"doc_{k}": v for k, v in document.items() if k.startswith("f1/")})

    single = ~loader.dataset.is_overprint[positions]
    if single.any():
        crops, crop_targets = probabilities[single], targets[single]
        crop = summarise(crops, crop_targets, tune_thresholds(crops, crop_targets))
        metrics["crop_macro_f1"] = crop["macro_f1"]
    return metrics


def save(path: Path, model, cfg: TrainConfig, metrics: dict, step: int) -> None:
    """State dict only -- the old loop also pickled the whole model object."""
    state = getattr(model, "_orig_mod", model).state_dict()
    torch.save(
        {
            "state_dict": state,
            "model": cfg.model,
            "dual_view": cfg.data.dual_view,
            "share_backbone": cfg.share_backbone,
            "step": step,
            "val_metrics": metrics,
        },
        path,
    )
    path.with_suffix(".json").write_text(json.dumps({"step": step, **metrics}, indent=2))
