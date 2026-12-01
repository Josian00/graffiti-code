"""All tunable settings, in one place.

Scale note that motivates most of the defaults: the scans are 2400 dpi, so
1 px = 10.58 um. A 1200 dpi printer dot is ~2 px, an inkjet droplet 2-5 px, an
offset halftone cell at 150 lpi ~16 px. The discriminative microstructure
therefore lives at 2-16 px -- the very top of the frequency band -- which is
why nothing here resizes, blurs or resamples more than it has to.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PrepareConfig:
    """Stage 1: scans -> document table, split, and the tile store."""

    scans_dir: str = "F:/PaperDataset+"
    annotations: str = "F:/PaperDataset+/annotations.csv"
    out_dir: str = "F:/pp_tiles"

    tile_px: int = 1024  # native-resolution tile; serves both views
    tiles_per_doc: int = 40  # 40 x 1024^2 covers ~8.4% of a sheet (100 crops covered 1.0%)

    # A tile is kept only if it passes BOTH tests. Entropy alone is a histogram
    # statistic: it cannot tell sharp halftone from blurred mush, and it scores
    # a flat solid-ink flood as uninformative.
    min_ink_coverage: float = 0.03  # reject blank paper
    max_ink_coverage: float = 0.99  # reject saturated solids where nothing is visible
    min_detail: float = 2.0  # mean |Laplacian|; rejects out-of-focus/empty areas

    paper_white_percentile: float = 99.0  # per-scan white point, not a constant
    ink_threshold: float = 0.90  # fraction of paper white below which a pixel is ink
    paper_threshold: float = 0.55  # above this fraction of paper white counts as sheet
    paper_line_fraction: float = 0.20  # sheet rows/columns are this bright-fraction full
    roi_margin_px: int = 512  # inset past crop marks, registration marks and edge text
    split_ratios: tuple[float, float, float] = (0.7, 0.15, 0.15)
    resplit: bool = False  # reassign splits over an existing store, no re-tiling
    seed: int = 0


@dataclass
class DataConfig:
    """Stage 2: tile store -> augmented training views."""

    tiles_dir: str = "F:/pp_tiles"
    out_px: int = 224  # what the backbone sees

    # Two views of the same place. The micro view is native resolution (2.37 mm,
    # ~14 halftone cells); the macro view is the whole tile downsampled 4x
    # (10.8 mm of context). Scale is never traded for context inside one view.
    dual_view: bool = True
    rotate_px: int = 384  # > 224*sqrt(2), so rotation never pulls in padding

    # Geometry. "free" rotates by any angle (bicubic, from the oversized window)
    # for handheld/magnifier invariance; "dihedral" uses only the 8 lossless
    # flip/90-degree symmetries, which preserves halftone screen angle.
    rotation: str = "free"  # "free" | "dihedral"
    scale_jitter: float = 0.1  # +/-10% effective dpi, applied at native resolution
    scale_jitter_p: float = 0.15

    # Colour. Absolute colour is a shortcut here: artwork and process are
    # confounded, so "cyan => offset" would score well and transfer badly.
    # "decorrelate" keeps microstructure pixel-exact while making absolute hue
    # uninformative. "scanner" is the honest-acquisition comparison arm.
    color_policy: str = "decorrelate"  # "decorrelate" | "scanner" | "gray"
    channel_permute_p: float = 0.5
    hue_rotate_p: float = 0.5
    grayscale_p: float = 0.2

    # Mild, realistic scanner variation -- the range two scanners actually differ
    # by, not the +/-108 degrees of hue the old ColorJitter(0.3) applied.
    brightness: float = 0.08
    contrast: float = 0.08
    saturation: float = 0.05
    hue: float = 0.02
    channel_gain: float = 0.05  # per-channel white balance

    # Acquisition nuisances. These are where the cross-lab gap lives.
    blur_sigma: tuple[float, float] = (0.0, 0.6)  # defocus / MTF mismatch
    blur_p: float = 0.2
    jpeg_quality: tuple[int, int] = (60, 100)  # phone photos are never TIFF
    jpeg_p: float = 0.15
    noise_sigma: tuple[float, float] = (0.005, 0.02)  # sensor noise
    chroma_shift_p: float = 0.2  # +/-1 px R/B misregistration

    # Camera illumination, measured from flat-field shots of the phone/loupe
    # rig this model is meant to run on. Its exposure range is 3.36 stops
    # (10.3x in linear light; only 2.9x in sRGB, because gamma hides it), and
    # its vignetting tilts a single 224 px crop by 16.5% at the dark end
    # (26% p90, 48% worst) while drifting channel ratios by up to 0.18.
    # Applied in linear light, where an exposure change actually is a multiply.
    exposure_stops: tuple[float, float] = (-3.4, 0.3)
    exposure_p: float = 0.5
    illumination_tilt: float = 0.30  # peak-to-peak luminance gradient across a crop
    illumination_color_tilt: float = 0.18  # extra per-channel spread
    illumination_p: float = 0.5

    # Synthetic overprints: composite a second process onto a single-process
    # crop through its own ink mask. Exact labels, unlike the real overprinted
    # sheets whose document-level labels are wrong for most crops.
    overprint_p: float = 0.35

    # Divide each crop by its own paper white before the fixed normalisation.
    # Exposure carries no class information -- it is a camera setting -- so
    # this removes the degree of freedom outright instead of hoping the
    # augmentation covers it. It is what a densitometer does: ink density is
    # measured relative to the substrate, which is what makes the reading
    # device-independent. Applied at train and test alike.
    white_normalize: bool = True
    white_percentile: float = 99.0
    white_floor: float = 0.25  # a crop buried in solid ink must not be rescaled wildly

    normalize_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalize_std: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass
class TrainConfig:
    """Stage 3: training."""

    data: DataConfig = field(default_factory=DataConfig)
    model: str = "convnext_tiny"
    share_backbone: bool = True  # one backbone over both views; halves parameters

    batch_size: int = 32
    lr: float = 1e-4
    head_lr_multiplier: float = 10.0  # the head starts from scratch
    layer_decay: float = 0.75  # layer-wise LR decay; <=0 disables
    weight_decay: float = 1e-4

    max_steps: int = 40_000
    warmup_steps: int = 1_000
    eval_every: int = 1_000
    # What early stopping watches. "auc" is threshold-free, so a rare class
    # with five validation documents cannot lurch the score by 0.2 when one
    # of them flips; "macro_f1" and "weighted_f1" are the thresholded views.
    select_on: str = "auc"
    patience_evals: int = 10  # stop after this many evaluations without progress
    min_delta: float = 1e-3
    max_hours: float = 12.0

    loss: str = "asl"  # "asl" | "bce"
    asl_gamma_neg: float = 4.0
    asl_gamma_pos: float = 0.0
    asl_clip: float = 0.05
    pos_weight_clip: float = 10.0
    # Damps the class weighting. ASL's gamma_neg already corrects imbalance,
    # so weighting it at full strength corrects twice: the model over-predicts
    # the rare classes and saturates (39% of probabilities above 0.9).
    pos_weight_power: float = 0.5

    ema_decay: float = 0.999  # <=0 disables
    amp: bool = True  # bfloat16; the RTX 3070 supports it, no GradScaler needed
    channels_last: bool = True
    compile_model: bool = False

    num_workers: int = 8
    prefetch_factor: int = 4
    steps_per_epoch_sample: int = 2_000  # training samples drawn per "epoch" unit

    out_dir: str = "runs/convnext_dualview"
    seed: int = 0


@dataclass
class EvalConfig:
    """Stage 4: evaluation."""

    data: DataConfig = field(default_factory=DataConfig)
    checkpoint: str = "runs/convnext_dualview/best.pt"
    split: str = "test"
    # Smaller than training's: this tool runs float32 for precise confidences,
    # and float32 at 224px needs a modest batch to stay clear of the 8 GB limit.
    batch_size: int = 24
    crops_per_tile: int = 4  # deterministic coverage of each tile
    tta: bool = True  # average logits over the 8 lossless dihedral transforms
    tune_thresholds_on: str = "val"  # per-class thresholds beat a fixed 0.5
    calibrate: bool = True  # temperature-scale the probabilities, fitted on val
    num_workers: int = 8
    # Where to persist the raw per-crop predictions, if anywhere. A TTA pass
    # over two splits takes half an hour; anything that wants to re-analyse
    # those numbers should not have to pay for them twice.
    dump: str = ""
