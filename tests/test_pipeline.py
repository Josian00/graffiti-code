"""Invariants that guard the bugs this pipeline was built to fix.

Pure unit tests -- none of them need the tile store, so they run anywhere:

    python -m pytest tests/ -q      # or, with no pytest installed:
    python tests/test_pipeline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from printpipe.augment import (
    ScanAugment,
    apply_dihedral,
    linear_to_srgb,
    normalize_to_paper_white,
    rotate_crop,
    srgb_to_linear,
)
from printpipe.config import DataConfig
from printpipe.config import TrainConfig
from printpipe.data import supervision_mask
from printpipe.engine import LAYER_BANDS, cosine_with_warmup, parameter_groups
from printpipe.labels import CLASSES, canonical, group_key
from printpipe.losses import (
    MaskedAsymmetricLoss,
    MaskedBCE,
    build_loss,
    effective_positive_rate,
    pos_weight,
)
from printpipe.metrics import (
    apply_temperature,
    expected_calibration_error,
    f1_per_class,
    fit_temperature,
    mean_auc,
    summarise,
    tune_thresholds,
)
from printpipe.overprint import composite

SEED = 0


def _sample(n: int = 400, classes: int = 4):
    rng = np.random.default_rng(SEED)
    targets = (rng.random((n, classes)) > 0.6).astype(np.float32)
    probabilities = np.clip(targets * 0.7 + rng.random((n, classes)) * 0.5, 0, 1)
    return probabilities.astype(np.float32), targets


# --------------------------------------------------------------------- labels


def test_known_typos_map_onto_the_canonical_classes():
    assert canonical("HighWet-Offset(Security)Sec") == "Wet-Offset(Security)"
    assert canonical("InDrop-On-Demand-Inkjetkjet") == "Drop-On-Demand-Inkjet"
    assert canonical("Dry-Toner-Xerograhy") == "Dry-Toner-Xerography"
    assert all(canonical(name) == name for name in CLASSES)


def test_group_key_strips_the_repeat_counter():
    assert group_key("Offset-commercial_01") == group_key("Offset-commercial_17")
    assert group_key("Elektrophoto(Indigo)-matt135g-1") == "Elektrophoto(Indigo)-matt135g"
    # different substrates must not collapse into one group
    assert group_key("Inkjet-monolimatte200g_01") != group_key("Inkjet-photopaper180g_01")


# ---------------------------------------------------------------- supervision


def test_overprinted_crops_supervise_only_their_negatives():
    labels = np.array([1, 0, 1, 0], dtype=np.float32)
    assert supervision_mask(labels, is_overprint=True).tolist() == [0, 1, 0, 1]
    assert supervision_mask(labels, is_overprint=False).tolist() == [1, 1, 1, 1]


# -------------------------------------------------------------------- metrics


def test_f1_matches_sklearn():
    probabilities, targets = _sample()
    thresholds = np.full(targets.shape[1], 0.5)
    expected = f1_score(targets > 0.5, probabilities >= 0.5, average=None, zero_division=0)
    assert np.allclose(f1_per_class(probabilities, targets, thresholds), expected)

    scores = summarise(probabilities, targets, thresholds)
    for name, average in (("macro_f1", "macro"), ("weighted_f1", "weighted")):
        assert np.isclose(
            scores[name],
            f1_score(targets > 0.5, probabilities >= 0.5, average=average, zero_division=0),
        )


def test_masked_entries_do_not_affect_the_score():
    probabilities, targets = _sample()
    rng = np.random.default_rng(SEED)
    mask = (rng.random(targets.shape) > 0.3).astype(np.float32)
    thresholds = np.full(targets.shape[1], 0.5)

    corrupted = probabilities.copy()
    corrupted[mask == 0] = 1 - corrupted[mask == 0]
    assert np.allclose(
        f1_per_class(probabilities, targets, thresholds, mask),
        f1_per_class(corrupted, targets, thresholds, mask),
    )


def test_tuned_thresholds_never_lose_to_a_fixed_half():
    probabilities, targets = _sample()
    fixed = f1_per_class(probabilities, targets, np.full(targets.shape[1], 0.5))
    tuned = f1_per_class(probabilities, targets, tune_thresholds(probabilities, targets))
    assert (tuned + 1e-9 >= fixed).all()


def test_mean_auc_is_stable_where_thresholded_f1_quantises():
    """Validation has 5 Liquid-Toner documents, so its F1 jumps by ~0.2 per flip."""
    rng = np.random.default_rng(SEED)
    positives, negatives = 5, 60
    targets = np.zeros((positives + negatives, 1), dtype=np.float32)
    targets[:positives] = 1.0

    # A ranking that degrades smoothly as one positive is pushed down the list.
    f1_values, auc_values = [], []
    for demotion in np.linspace(0.9, 0.1, 9):
        probabilities = np.concatenate(
            [np.full(positives - 1, 0.9), [demotion], rng.uniform(0, 0.5, negatives)]
        ).astype(np.float32).reshape(-1, 1)
        f1_values.append(f1_per_class(probabilities, targets, np.array([0.5]))[0])
        auc_values.append(mean_auc(probabilities, targets))

    assert max(np.abs(np.diff(auc_values))) < max(np.abs(np.diff(f1_values)))
    assert 0.0 <= min(auc_values) and max(auc_values) <= 1.0


def test_mean_auc_skips_classes_with_no_negatives():
    targets = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    probabilities = np.array([[0.9, 0.5], [0.1, 0.5]], dtype=np.float32)
    assert mean_auc(probabilities, targets) == 1.0  # second class is all-positive, skipped


# --------------------------------------------------------------------- losses


def test_masked_bce_reduces_to_bce_and_ignores_masked_entries():
    torch.manual_seed(SEED)
    logits, targets = torch.randn(400, 4), (torch.rand(400, 4) > 0.6).float()
    weights = torch.ones(4)
    loss_fn = MaskedBCE(weights)

    reference = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=weights
    )
    assert torch.allclose(loss_fn(logits, targets, torch.ones_like(targets)), reference, atol=1e-6)

    mask = (torch.rand(400, 4) > 0.3).float()
    perturbed = logits.clone()
    perturbed[mask == 0] += 7.0
    assert torch.allclose(loss_fn(logits, targets, mask), loss_fn(perturbed, targets, mask), atol=1e-6)


def test_asymmetric_loss_reduces_to_bce_without_focusing():
    torch.manual_seed(SEED)
    logits, targets = torch.randn(400, 4), (torch.rand(400, 4) > 0.6).float()
    plain = MaskedAsymmetricLoss(gamma_neg=0.0, gamma_pos=0.0, clip=0.0)
    assert torch.allclose(
        plain(logits, targets, torch.ones_like(targets)),
        torch.nn.functional.binary_cross_entropy_with_logits(logits, targets),
        atol=1e-5,
    )


def test_every_loss_actually_uses_the_class_weights():
    """build_loss silently dropped `weights` for ASL, so the rarest class --
    pos_weight 7.17 -- was trained unweighted in every run."""
    torch.manual_seed(SEED)
    logits, targets = torch.randn(200, 4), (torch.rand(200, 4) > 0.7).float()
    mask = torch.ones_like(targets)
    flat, skewed = torch.ones(4), torch.tensor([1.0, 8.0, 1.0, 1.0])

    for name in ("bce", "asl"):
        cfg = TrainConfig()
        a = build_loss(name, flat, cfg)(logits, targets, mask)
        b = build_loss(name, skewed, cfg)(logits, targets, mask)
        assert not torch.allclose(a, b), f"{name} ignores its class weights"


def test_asl_weights_raise_the_cost_of_missing_a_rare_positive():
    torch.manual_seed(SEED)
    targets = torch.zeros(1, 2)
    targets[0, 1] = 1.0                      # class 1 present, and predicted wrongly
    logits = torch.tensor([[2.0, -2.0]])
    mask = torch.ones_like(targets)
    light = MaskedAsymmetricLoss(weights=torch.tensor([1.0, 1.0]))(logits, targets, mask)
    heavy = MaskedAsymmetricLoss(weights=torch.tensor([1.0, 8.0]))(logits, targets, mask)
    assert heavy > light


def test_pos_weight_is_negatives_over_positives():
    weights = pos_weight(np.array([100.0, 50.0, 25.0]), total=500, clip=10.0)
    assert weights.tolist() == [4.0, 9.0, 10.0]  # last one clipped from 19


def test_synthetic_overprints_raise_the_effective_positive_rate():
    """Weighting off the static table over-weights the rarest class most."""
    counts, total = np.array([920.0, 440.0, 960.0, 840.0]), 3160
    static = counts / total
    effective = effective_positive_rate(counts, total, overprint_p=0.35)

    assert (effective > static).all()
    rarest, commonest = int(np.argmin(static)), int(np.argmax(static))
    inflation = effective / static
    assert inflation[rarest] > inflation[commonest]  # the rare class gains most

    unaware = pos_weight(counts, total, overprint_p=0.0)
    aware = pos_weight(counts, total, overprint_p=0.35)
    assert aware[rarest] < unaware[rarest] * 0.75  # and is most over-weighted without it
    assert torch.allclose(pos_weight(counts, total, overprint_p=0.0), unaware)


def test_pos_weight_power_damps_the_correction():
    counts, total = np.array([920.0, 440.0, 960.0, 840.0]), 3160
    full = pos_weight(counts, total, overprint_p=0.35, power=1.0)
    half = pos_weight(counts, total, overprint_p=0.35, power=0.5)
    assert (half <= full + 1e-6).all() and (half >= 1.0).all()
    assert torch.allclose(half, full.sqrt(), atol=1e-5)


# -------------------------------------------------------------------- engine


def test_layer_decay_bands_every_parameter_once_and_stays_trainable():
    """Decaying per parameter rather than per band gives 0.75**299, i.e. frozen."""
    from printpipe.models import MultiViewNet

    model = MultiViewNet("convnext_tiny", 4, num_views=2, share=True)
    cfg = TrainConfig(lr=1e-4, layer_decay=0.75, head_lr_multiplier=10.0)
    groups = parameter_groups(model, cfg)

    covered = [id(p) for group in groups for p in group["params"]]
    assert sorted(covered) == sorted(id(p) for p in model.parameters())
    assert len(covered) == len(set(covered))  # no parameter in two groups

    assert len(groups) <= LAYER_BANDS + 1
    body = [g["lr"] for g in groups[1:]]
    assert groups[0]["lr"] == cfg.lr * cfg.head_lr_multiplier
    assert max(body) == cfg.lr
    assert min(body) > cfg.lr * 1e-3  # shallow layers still learn


def test_cosine_schedule_warms_up_then_decays_to_zero():
    cfg = TrainConfig(max_steps=1000, warmup_steps=100)
    assert cosine_with_warmup(0, cfg) < 0.02
    assert cosine_with_warmup(99, cfg) == 1.0
    assert cosine_with_warmup(550, cfg) < 1.0
    assert cosine_with_warmup(1000, cfg) < 1e-6


# ------------------------------------------------------------------ geometry


def test_rotation_never_introduces_padding():
    """The old RandomRotation left ~11.7% of every crop as black fill."""
    cfg = DataConfig(rotation="free")
    augment = ScanAugment(cfg, train=True)
    window = torch.randint(40, 215, (3, cfg.rotate_px, cfg.rotate_px), dtype=torch.uint8)

    for angle in range(0, 360, 15):
        params = augment.sample(np.random.default_rng(SEED))
        params.angle, params.scale = float(angle), 1.1  # widest crop the jitter allows
        view = augment.micro_view(window, params)
        assert view.shape[-1] == cfg.out_px
        assert (view.sum(0) == 0).float().mean().item() == 0.0


def test_dihedral_transforms_are_lossless_and_cyclic():
    image = torch.randint(0, 255, (3, 32, 32), dtype=torch.uint8)
    assert torch.equal(apply_dihedral(image, 0), image)
    for index in range(8):
        rotated = apply_dihedral(image, index)
        assert sorted(rotated.flatten().tolist()) == sorted(image.flatten().tolist())


def test_rotate_crop_by_full_turn_recovers_the_centre():
    image = torch.randint(40, 215, (3, 64, 64), dtype=torch.uint8)
    for degrees in (0.0, 360.0):
        turned = rotate_crop(image, degrees, keep=32, out=32).float()
        assert (turned - image[:, 16:48, 16:48].float()).abs().max() <= 1.0


def test_unrotated_unscaled_micro_view_resamples_nothing():
    """`rotation="dihedral"` is only lossless if this stays a plain crop."""
    cfg = DataConfig(rotation="dihedral")
    augment = ScanAugment(cfg, train=True)
    window = torch.randint(0, 255, (3, cfg.rotate_px, cfg.rotate_px), dtype=torch.uint8)
    params = augment.sample(np.random.default_rng(SEED))
    params.angle, params.scale, params.dihedral = 0.0, 1.0, 0
    edge = (cfg.rotate_px - cfg.out_px) // 2
    expected = window[:, edge : edge + cfg.out_px, edge : edge + cfg.out_px]
    assert torch.equal(augment.micro_view(window, params), expected)


# ------------------------------------------------------- camera illumination


def test_srgb_linear_round_trip():
    values = torch.linspace(0.0, 1.0, 256)
    assert torch.allclose(linear_to_srgb(srgb_to_linear(values)), values, atol=1e-5)


def test_exposure_is_multiplicative_in_linear_light_not_srgb():
    """The camera's 3.36 stops look like only 2.9x in sRGB; gamma hides the rest.

    White normalisation is off here so the exposure change is observable; with
    it on, cancelling this is exactly the point (see the test above).
    """
    cfg = DataConfig(white_normalize=False)
    augment = ScanAugment(cfg, train=True)
    flat = torch.full((3, 32, 32), 200, dtype=torch.uint8)

    params = augment.sample(np.random.default_rng(SEED))
    params.illumination, params.noise_sigma = None, 0.0
    params.gains, params.brightness, params.contrast = (1.0, 1.0, 1.0), 1.0, 1.0
    params.saturation, params.hue, params.chroma_shift = 1.0, 0.0, (0, 0)
    params.blur_sigma, params.jpeg_quality = None, None
    params.permutation, params.hue_rotation, params.grayscale = None, None, False

    params.exposure = 2.0 ** -3.36
    darkened = augment.appearance(flat, params)
    params.exposure = 1.0
    reference = augment.appearance(flat, params)

    mean = torch.tensor(cfg.normalize_mean).view(3, 1, 1)
    std = torch.tensor(cfg.normalize_std).view(3, 1, 1)
    before = float((reference * std + mean).mean())
    after = float((darkened * std + mean).mean())
    # a linear-light drop of 3.36 stops shows up as roughly 2.5-3.5x in sRGB
    assert 2.3 < before / after < 3.6, before / after


def test_illumination_field_is_smooth_and_identity_is_a_no_op():
    cfg = DataConfig()
    augment = ScanAugment(cfg, train=False)
    image = torch.randint(60, 200, (3, 64, 64), dtype=torch.uint8)
    params = augment.sample(np.random.default_rng(SEED))
    assert params.exposure == 1.0 and params.illumination is None

    train_augment = ScanAugment(cfg, train=True)
    drawn = [train_augment.sample(np.random.default_rng(i)).illumination for i in range(200)]
    fields = torch.stack([f for f in drawn if f is not None])
    assert fields.shape[1:] == (3, 2, 2)
    spread = float((fields.amax(dim=(2, 3)) - fields.amin(dim=(2, 3))).max())
    assert spread <= cfg.illumination_tilt + cfg.illumination_color_tilt + 1e-6


def test_paper_white_normalisation_cancels_exposure():
    """Exposure is a camera setting, so it is removed rather than augmented over."""
    torch.manual_seed(SEED)
    # Paper white near 0.80, as the real scans measure; a crop whose white sits
    # at 0.95 clips as soon as it is brightened, and clipped highlights are
    # gone for good -- no normalisation recovers them.
    crop = (torch.rand(3, 96, 96) * 0.55 + 0.25).clamp(0, 1)

    def expose(x, stops):
        return linear_to_srgb(srgb_to_linear(x) * (2.0**stops)).clamp(0, 1)

    reference = normalize_to_paper_white(crop)
    for stops in (-2.0, -1.0, 0.3):
        plain = (expose(crop, stops) - crop).abs().mean()
        whitened = (normalize_to_paper_white(expose(crop, stops)) - reference).abs().mean()
        assert whitened < plain / 4, (stops, float(plain), float(whitened))


def test_paper_white_floor_protects_a_crop_buried_in_ink():
    dark = torch.full((3, 32, 32), 0.05)
    out = normalize_to_paper_white(dark, floor=0.25)
    assert out.max() <= 1.0 and out.max() < 0.3  # not blown up to white


# -------------------------------------------------------------- calibration


def test_temperature_scaling_improves_calibration_without_reordering():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(SEED)
    targets = (rng.random((4000, 4)) > 0.65).astype(np.float32)
    logits = ((targets * 3 - 1.5 + rng.normal(0, 1, (4000, 4))) * 2.5).astype(np.float32)

    before = 1.0 / (1.0 + np.exp(-logits))
    temperature = fit_temperature(logits, targets)
    after = apply_temperature(logits, temperature)

    assert expected_calibration_error(after, targets) < expected_calibration_error(before, targets)
    for i in range(targets.shape[1]):  # a positive scalar divide cannot reorder
        assert np.isclose(
            roc_auc_score(targets[:, i] > 0.5, before[:, i]),
            roc_auc_score(targets[:, i] > 0.5, after[:, i]),
        )


# ----------------------------------------------------------------- overprint


def test_overprint_only_darkens_and_leaves_paper_alone():
    base = torch.full((3, 32, 32), 200, dtype=torch.uint8)
    donor = torch.full((3, 32, 32), 200, dtype=torch.uint8)  # all paper, no ink
    assert torch.equal(composite(base, donor), base)

    donor[:, :16, :] = 40  # ink on the top half
    blended = composite(base, donor)
    assert (blended <= base).all()  # subtractive: never lighter
    assert torch.equal(blended[:, 16:, :], base[:, 16:, :])  # paper half untouched
    assert (blended[:, :16, :] < base[:, :16, :]).all()


if __name__ == "__main__":  # pytest is optional; this file runs on its own

    import traceback

    failures = 0
    for name, case in sorted(globals().items()):
        if not name.startswith("test_") or not callable(case):
            continue
        try:
            case()
            print(f"  ok    {name}")
        except Exception:
            failures += 1
            print(f"  FAIL  {name}")
            traceback.print_exc()
    print(f"\n{'FAILED' if failures else 'all tests passed'} ({failures} failure(s))")
    sys.exit(1 if failures else 0)
