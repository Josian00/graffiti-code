"""Does a head over the 1536-dim features beat pooling the 4 logits?

`tools/pool_sweep.py` found that no reweighting of the per-crop *logits* beats
their plain mean. That bounded a smaller family than it looked: the trained
head is Linear(1536, 4), so the logits are each crop's feature vector
projected onto four directions, and the remaining 1532 dimensions never reach
the pool at all.

Three heads are fitted on the frozen backbone's features, in increasing order
of what they can express:

    linear      mean of features -> Linear(width, 4)
    mlp         mean of features -> Linear -> GELU -> Linear
    attention   gated attention over crops (ABMIL), then Linear

`linear` is a weaker control than it looks, and it is worth being explicit
about why. A linear map commutes with the mean, so mean-of-features into a
linear head *is* mean-of-logits under some head: it can only differ from the
figure pool_sweep already reports by which head is fitted -- at document level
here, rather than per crop on the training split. So `mlp` is the first row
that tests a nonlinear readout of the pooled feature, and `attention` is the
first that tests what a per-crop weighting actually needs: weights that are a
function of the features rather than of the four class scores.

Fitted on the *validation* documents, not the training ones. The backbone
memorised its 79 training sheets, so their features are sharper there than
they will ever be at test, and a head fitted on them learns to trust a
crispness that does not generalise. Validation gives 80 documents from 12
groups the backbone never saw. Weight decay is chosen by leave-one-group-out
cross-validation inside the fitting split, and the test split is scored once.

    python tools/feature_probe.py --checkpoint runs/convnext_v2/best.pt
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run by path or with -m

import numpy as np
import pandas as pd
import torch
from torch import nn

from printpipe.config import EvalConfig
from printpipe.labels import NUM_CLASSES, SHORT_NAMES
from printpipe.metrics import mean_auc, summarise, tune_thresholds
from printpipe.models import MultiViewNet

from tools._cli import from_command_line
from tools.evaluate import _loader

FIT_ON = "val"  # never "train": the backbone has seen those sheets
EPOCHS = 300
LEARNING_RATE = 1e-3
# Spans four orders of magnitude on purpose. Fitting ~400k parameters on 80
# documents, cross-validation picks the largest value it is offered, so a grid
# that stopped at 1.0 would leave the question of whether it merely wanted
# more. Past the top of this range a head collapses to the base rate.
DECAYS = (1e-4, 1e-2, 1.0, 10.0, 100.0, 1000.0)


# ---------------------------------------------------------------- extraction


@torch.no_grad()
def extract(model: MultiViewNet, loader, device) -> dict[str, np.ndarray]:
    """Per-crop features, with each crop's document and label."""
    model.eval()
    features, targets, stems = [], [], []
    for views, label, _mask, position in loader:
        features.append(model.features(views.to(device, non_blocking=True)).float().cpu().numpy())
        targets.append(label.numpy())
        stems.append(loader.dataset.stems[position.numpy()].astype(str))
    return {
        "features": np.concatenate(features),
        "targets": np.concatenate(targets),
        "stems": np.concatenate(stems),
    }


def cached(path: Path, build) -> dict[str, np.ndarray]:
    """Extraction costs a full pass over the store; do it once per split."""
    if path.exists():
        with np.load(path) as stored:
            return {key: stored[key] for key in stored.files}
    data = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    return data


def as_bags(data: dict[str, np.ndarray]) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Group crops into one bag per document: (documents, crops, width).

    Every document contributes `tiles_per_doc * crops_per_tile` crops, so the
    bags are all the same length and no padding or masking is needed.
    """
    order = np.argsort(data["stems"], kind="stable")
    stems, features, targets = data["stems"][order], data["features"][order], data["targets"][order]
    names, counts = np.unique(stems, return_counts=True)
    if len(set(counts.tolist())) != 1:
        raise ValueError(f"ragged bags: documents hold between {counts.min()} and {counts.max()} crops")

    bags = torch.from_numpy(features).reshape(len(names), counts[0], features.shape[-1])
    labels = np.stack([targets[stems == name][0] for name in names])
    return bags, labels, names


# --------------------------------------------------------------------- heads


class MeanLinear(nn.Module):
    """The control: uniform pooling, then the same shape of head as the model's."""

    def __init__(self, width: int, classes: int):
        super().__init__()
        self.head = nn.Linear(width, classes)

    def forward(self, bags: torch.Tensor) -> torch.Tensor:
        return self.head(bags.mean(1))


class MeanMLP(nn.Module):
    """Uniform pooling, nonlinear readout."""

    def __init__(self, width: int, classes: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, classes))

    def forward(self, bags: torch.Tensor) -> torch.Tensor:
        return self.net(bags.mean(1))


class GatedAttention(nn.Module):
    """ABMIL: one weight per crop, computed from that crop's own features.

    This is the head the whole question is about -- it can down-weight a blank
    or blurred crop on evidence that never reaches the four class logits. Kept
    deliberately small, because it is fitted on 80 documents.
    """

    def __init__(self, width: int, classes: int, hidden: int = 128):
        super().__init__()
        self.value = nn.Linear(width, hidden)
        self.gate = nn.Linear(width, hidden)
        self.score = nn.Linear(hidden, 1)
        self.head = nn.Linear(width, classes)

    def weights(self, bags: torch.Tensor) -> torch.Tensor:
        attention = self.score(torch.tanh(self.value(bags)) * torch.sigmoid(self.gate(bags)))
        return torch.softmax(attention, dim=1)

    def forward(self, bags: torch.Tensor) -> torch.Tensor:
        return self.head((self.weights(bags) * bags).sum(1))


HEADS = {"linear": MeanLinear, "mlp": MeanMLP, "attention": GatedAttention}


# ------------------------------------------------------------------- fitting


def fit(factory, bags, labels, decay: float, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    head = factory(bags.shape[-1], NUM_CLASSES).to(bags.device)
    optimiser = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=decay)
    targets = torch.from_numpy(labels).float().to(bags.device)
    for _ in range(EPOCHS):
        loss = nn.functional.binary_cross_entropy_with_logits(head(bags), targets)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
    return head


@torch.no_grad()
def probabilities(head: nn.Module, bags: torch.Tensor) -> np.ndarray:
    return torch.sigmoid(head(bags)).cpu().numpy()


@torch.no_grad()
def effective_crops(head: nn.Module, bags: torch.Tensor) -> str:
    """How many crops the attention actually leans on: 1 / sum(w^2) per document.

    This is the inverse participation ratio of the attention weights. It equals
    the bag size when they are uniform -- which is to say when the head has
    rediscovered the plain mean -- and 1 when everything rides on a single
    crop. The point of reporting it is that cross-validation keeps asking for
    more weight decay, and decay drives these weights toward uniform, so the
    number says whether the fitted head is really a mean in disguise.
    """
    if not isinstance(head, GatedAttention):
        return "--"
    weights = head.weights(bags)
    return f"{float((1.0 / weights.pow(2).sum(1)).mean()):.0f}/{bags.shape[1]}"


def choose_decay(factory, bags, labels, groups: np.ndarray) -> float:
    """Leave-one-group-out CV inside the fitting split.

    Whole groups, not documents: sheets from one printer on one substrate are
    near-duplicates of each other, so holding out a document would leave its
    siblings in the fold and report a number far better than the truth.
    """
    best, chosen = -1.0, DECAYS[0]
    for decay in DECAYS:
        held = np.zeros_like(labels, dtype=float)
        for group in np.unique(groups):
            keep = groups != group
            mask = torch.from_numpy(keep).to(bags.device)
            head = fit(factory, bags[mask], labels[keep], decay)
            held[~keep] = probabilities(head, bags[~mask])
        score = mean_auc(held, labels)
        if score > best:
            best, chosen = score, decay
    return chosen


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
    print(f"{checkpoint['model']} from step {checkpoint['step']}", flush=True)

    out = Path(cfg.checkpoint).parent
    splits = {}
    for split in (FIT_ON, cfg.split):
        loader = _loader(cfg, split)
        data = cached(out / f"features_{split}.npz", lambda: extract(model, loader, device))
        splits[split] = as_bags(data)
        print(f"{split}: {splits[split][0].shape[0]} documents x {splits[split][0].shape[1]} crops "
              f"x {splits[split][0].shape[2]} features", flush=True)

    # Groups, for the cross-validation folds. Sheets printed twice carry a
    # trailing marker in the stem, which `group` in the document table strips.
    table = pd.read_csv(Path(cfg.data.tiles_dir) / "documents.csv").set_index("stem")
    group_of = table["group"].to_dict()

    fit_bags, fit_labels, fit_names = splits[FIT_ON]
    test_bags, test_labels, _ = splits[cfg.split]
    groups = np.array([group_of[name] for name in fit_names])

    rows = []

    # Baseline: the model's own trained head, applied per crop with the
    # probabilities averaged. Taken from these same features, before any
    # standardisation, so it is exactly comparable -- and it should reproduce
    # what pool_sweep reports for the mean of probabilities.
    trained = model.head.to("cpu")
    with torch.no_grad():
        baseline = {
            name: torch.sigmoid(trained(bags)).mean(1).numpy()
            for name, bags in (("fit", fit_bags), ("test", test_bags))
        }
    rows.append((
        "trained head, mean of probabilities", "--", baseline["test"],
        tune_thresholds(baseline["fit"], fit_labels), f"{fit_bags.shape[1]}/{fit_bags.shape[1]}",
    ))

    # Standardised on the fitting split only, so the test split contributes
    # nothing at all -- not even its mean.
    flat = fit_bags.reshape(-1, fit_bags.shape[-1])
    centre, spread = flat.mean(0), flat.std(0).clamp(min=1e-6)
    fit_bags = ((fit_bags - centre) / spread).to(device)
    test_bags = ((test_bags - centre) / spread).to(device)

    for name, factory in HEADS.items():
        decay = choose_decay(factory, fit_bags, fit_labels, groups)
        head = fit(factory, fit_bags, fit_labels, decay)
        tuned = tune_thresholds(probabilities(head, fit_bags), fit_labels)
        rows.append((
            name, f"{decay:g}", probabilities(head, test_bags), tuned,
            effective_crops(head, test_bags),
        ))
        print(f"fitted {name:10s} weight_decay {decay:g}", flush=True)

    print(f"\n{'head':36s} {'decay':>6s} {'crops':>8s} {'doc AUC':>8s} {'macro-F1':>9s}   per class")
    for name, decay, predicted, tuned, used in rows:
        scores = summarise(predicted, test_labels, tuned)
        per_class = " ".join(f"{n} {scores[f'f1/{n}']:.3f}" for n in SHORT_NAMES)
        print(f"{name:36s} {decay:>6s} {used:>8s} {mean_auc(predicted, test_labels):8.4f} "
              f"{scores['macro_f1']:9.4f}   {per_class}")


if __name__ == "__main__":
    main()
