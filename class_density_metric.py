"""
class_density_metric.py
========================
Per-crop, per-class "how densely does a class populate this crop" metric for the
Swin-T (swin_v2_t) print-technique classifier.

It combines two signals:

1. The model's Grad-CAM attention map for a class  -> *where* the model attributes
   the crop to that class (reuses the exact Grad-CAM path from vit_attention_maps.py).

2. The "Printed Area" (Bedruckte Flaeche) map from Graffiti_PrintedArea_Metrics.pdf
   -> *how much ink* actually covers each pixel. Per the PDF, a pixel's ink amount is
   the darkest colour channel (min(R,G,B)) after a white-point / tonal correction
   ("Tonwertkorrektur"); overprint is NOT double counted (max across inks, not sum),
   and the mean of that array is the crop's printed area. The darkest-channel variant
   is the one the PDF says should sit close to "Accumulated CMYK = K".

The class density is then the printed area *restricted to* the pixels the model
attributes to that class -- i.e. blank paper never counts, and only ink the model
believes belongs to the class does. Two flavours are reported per class:

    coverage = mean(ink * class_weight)         # absolute: share of the whole crop
                                                #   that is inked AND attributed here
    share    = sum(ink * class_weight)/sum(ink) # relative: of all inked area in the
                                                #   crop, the fraction attributed here

where class_weight is set by MASK_MODE: "binary" -> 1 where normalised attention
>= ATTENTION_THRESHOLD else 0 (discriminative top region; the maps of competing
classes are anti-correlated, so these rarely overlap); "soft" -> the normalised
attention itself, so co-occurring classes share the same ink in proportion.

Both are also reported confidence-gated: a class whose sigmoid confidence for the
crop is below CONF_THRESHOLD is treated as absent (density 0), so a spurious,
auto-normalised Grad-CAM blob in a crop that does not contain the class cannot
inflate the number.

Outputs
-------
* returns a list of per-crop result dicts (for programmatic use),
* writes <OUTPUT_DIR>/class_density.csv (one row per crop),
* writes annotated crop PNGs to <OUTPUT_DIR>/crops/ (SAVE_ANNOTATED_CROPS),
* optionally writes ink-map previews to <OUTPUT_DIR>/ink/ (SAVE_INK_MAPS).

Run:
    python class_density_metric.py              # process LARGE_IMAGE_PATH
    python class_density_metric.py selftest     # validate the metric math, no model
"""

import os
import sys
import csv
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import transforms
from torchvision.models import swin_v2_t
from tqdm import tqdm

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
LARGE_IMAGE_PATH = r"F:\PaperDataset+\Offset-Elektrophoto_01.tif"   # image (or single crop) to score
MODEL_STATE_DICT_PATH = "models_paper/swint_best_paper+_100-30-30_final.pth"
OUTPUT_DIR = "class_density_out2"

NUM_CLASSES = 4
CLASS_NAMES = ["Dry-Toner", "Liquid-Toner", "Offset", "Inkjet"]

# Crop geometry. 560x560 @1200dpi matches the crop size in the PDF and WINDOW_SIZE in
# vit_attention_maps.py. STEP_SIZE == WINDOW_SIZE -> non-overlapping tiles, so every crop
# gets exactly one, independent metric row (set STEP_SIZE < WINDOW_SIZE to overlap).
WINDOW_SIZE = 560
STEP_SIZE = 560

# --- Metric parameters -----------------------------------------------------------------
# Grad-CAM is auto-normalised to its own peak per crop; a pixel counts as "this class"
# where the normalised attention is >= ATTENTION_THRESHOLD (fraction of the crop's peak).
ATTENTION_THRESHOLD = 0.5
# A class with sigmoid confidence < CONF_THRESHOLD for the crop is treated as absent.
CONF_THRESHOLD = 0.5

# How the class attention weights the ink when accumulating density:
#   "binary" -> count ink where normalised attention >= ATTENTION_THRESHOLD. The maps of
#               competing classes are anti-correlated, so their regions rarely overlap
#               (this is discriminative evidence, not physical class extent).
#   "soft"   -> weight ink by the normalised attention itself, so co-occurring classes
#               share the same ink in proportion to attention (overlap is preserved).
MASK_MODE = "binary"

# White point / tonal correction ("Tonwertkorrektur"). This is the grey level (0-255) of
# UNPRINTED paper; pixels at/above it map to 0 ink. The PDF says this must be determined
# experimentally -- set WHITE_POINT to that measured value for calibrated results. Left as
# None it is auto-estimated per crop as a high percentile of the darkest-channel image,
# which removes paper-fibre noise but is only an approximation.
WHITE_POINT = None
WHITE_POINT_PERCENTILE = 99.0
BLACK_POINT = 0.0            # grey level mapping to full ink (usually 0)

# --- Overlay / annotation --------------------------------------------------------------
# Per-class colour (BGR) for the "where did the model detect this class" overlay drawn on
# each crop. Only classes that are present (confidence-gated) are drawn, and the overlay
# marks the exact attention region the class's coverage/share are measured over.
CLASS_COLORS = {
    0: (0, 200, 0),      # Dry-Toner    - green
    1: (255, 170, 0),    # Liquid-Toner - azure
    2: (0, 0, 255),      # Offset       - red
    3: (255, 0, 255),    # Inkjet       - magenta
}
OVERLAY_MODE = "outline"   # "outline" | "tint" | "both" | "none"
OVERLAY_ALPHA = 0.35       # tint opacity for "tint" / "both"

SAVE_ANNOTATED_CROPS = True
SAVE_INK_MAPS = False
MAX_CROPS = None            # cap crops processed (None = all); handy for the ~1.2 GB source image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------------------
# Printed-area (ink) map  --  the PDF metric, pure image processing (no model)
# --------------------------------------------------------------------------------------
def compute_ink_map(crop_rgb, white_point=None, black_point=BLACK_POINT):
    """Per-pixel printed-area coverage in [0, 1] (1 == full ink), per the PDF.

    crop_rgb : uint8 array, H x W x 3, RGB.
    Returns  : float32 array, H x W.

    Ink amount = darkest colour channel (captures the strongest/most-absorbing ink at
    the pixel; overprint of several inks is not double counted). A white-point / tonal
    correction maps unprinted paper to 0 and full black to 1.
    """
    gray = crop_rgb.min(axis=2).astype(np.float32)      # darkest channel per pixel
    wp = np.percentile(gray, WHITE_POINT_PERCENTILE) if white_point is None else float(white_point)
    denom = max(wp - black_point, 1.0)                   # floor guards a near-fully-inked field
    ink = (wp - gray) / denom
    return np.clip(ink, 0.0, 1.0)


def estimate_white_point(img_rgb, percentile=WHITE_POINT_PERCENTILE):
    """Estimate the unprinted-paper grey level from the darkest-channel histogram.

    Apply this ONCE to the whole scan (where ample paper white is visible) and reuse the
    single value for every crop -- per-crop estimation is unreliable on homogeneous crops
    (a fully-inked crop has no paper to measure). This mirrors the PDF's single,
    experimentally determined Tonwertkorrektur; set WHITE_POINT to that measured value to
    skip estimation entirely.
    """
    gray = img_rgb.min(axis=2)
    return float(np.percentile(gray, percentile))


def compute_class_densities(ink, gradcam_maps, confidences,
                            attention_threshold=ATTENTION_THRESHOLD,
                            conf_threshold=CONF_THRESHOLD,
                            mask_mode=None):
    """Combine the ink map with per-class Grad-CAM into density metrics.

    ink          : H x W float [0,1] printed-area map (from compute_ink_map).
    gradcam_maps : {class_idx: H x W float raw Grad-CAM} (same H,W as ink).
    confidences  : {class_idx: float sigmoid confidence for the crop}.
    mask_mode    : "binary" | "soft" (defaults to module MASK_MODE). "binary" counts ink
                   where normalised attention >= attention_threshold; "soft" weights ink by
                   the normalised attention itself, so co-occurring classes share the ink.
    Returns      : (result, attn_maps) where
                   result    = {"printed_area": float, "classes": {class_idx: {...}}},
                   attn_maps = {class_idx: H x W float [0,1]} normalised attention (for overlays).
    """
    if mask_mode is None:
        mask_mode = MASK_MODE
    printed_area = float(ink.mean())
    ink_sum = float(ink.sum()) + 1e-8
    classes = {}
    attn_maps = {}
    for c, cam in gradcam_maps.items():
        cam_norm = cam / (float(cam.max()) + 1e-8)              # normalise to this crop's peak
        attn_maps[c] = cam_norm
        if mask_mode == "soft":
            weight = cam_norm                                  # graded: every pixel contributes
        else:
            weight = (cam_norm >= attention_threshold).astype(np.float32)   # top region only
        inked = ink * weight
        coverage = float(inked.mean())                          # absolute (share of whole crop)
        share = float(inked.sum() / ink_sum)                    # relative (share of inked area)
        conf = float(confidences[c])
        present = conf >= conf_threshold
        classes[c] = {
            "conf": conf,
            "present": bool(present),
            "coverage": coverage,
            "share": share,
            "coverage_gated": coverage if present else 0.0,
            "share_gated": share if present else 0.0,
        }
    return {"printed_area": printed_area, "classes": classes}, attn_maps


# --------------------------------------------------------------------------------------
# Model + Grad-CAM  (mirrors vit_attention_maps.py: swin_v2_t, 560px input, norm1 layer)
# --------------------------------------------------------------------------------------
def init_model():
    model = swin_v2_t(weights="DEFAULT")
    model.head = nn.Linear(model.head.in_features, NUM_CLASSES)
    try:
        model.load_state_dict(torch.load(MODEL_STATE_DICT_PATH, map_location=device, weights_only=True))
    except Exception as e:
        print(f"Warning: could not load weights ({e}). Using ImageNet init.")
    return model.to(device).eval()


def register_gradcam_hooks(model):
    """Hook the last Swin block's norm1; return (gradients, activations) buffers."""
    gradients, activations = [], []

    def save_gradient(module, grad_input, grad_output):
        gradients.append(grad_output[0].detach() if isinstance(grad_output, tuple) else grad_output.detach())

    def save_activation(module, inp, output):
        activations.append(output[0].detach() if isinstance(output, tuple) else output.detach())

    target_layer = model.features[-1][-1].norm1
    target_layer.register_forward_hook(save_activation)
    target_layer.register_full_backward_hook(save_gradient)
    return gradients, activations


def crop_gradcams(model, gradients, activations, input_tensor):
    """One forward + per-class backward; returns (confidences[np], {class: HxW Grad-CAM})."""
    activations.clear()
    logits = model(input_tensor)                                # [1, NUM_CLASSES]
    confidences = torch.sigmoid(logits)[0].detach().cpu().numpy()
    if not activations:
        return confidences, {}

    current_act = activations[0].clone()                        # [1, H, W, C] (torchvision Swin)
    gradcam_maps = {}
    for c in range(NUM_CLASSES):
        gradients.clear()
        model.zero_grad()
        logits[0, c].backward(retain_graph=True)
        if not gradients:
            continue
        grad = gradients[0].permute(0, 3, 1, 2)                 # -> [1, C, H, W]
        act = current_act.permute(0, 3, 1, 2)
        weights = torch.mean(grad, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * act, dim=1).squeeze()
        cam = F.relu(cam).detach().cpu().numpy()
        gradcam_maps[c] = cv2.resize(cam, (WINDOW_SIZE, WINDOW_SIZE))
    return confidences, gradcam_maps


def analyze_crop(model, gradients, activations, transform, crop_rgb, white_point=None):
    """Full per-crop pipeline. crop_rgb: uint8 HxWx3 RGB (WINDOW_SIZE square).

    Returns (result_dict, ink_map, attn_maps) or (None, None, None) if activations were
    not captured. attn_maps = {class_idx: HxW float [0,1]} normalised attention, for the overlay.
    """
    tensor = transform(np.ascontiguousarray(crop_rgb)).unsqueeze(0).to(device).requires_grad_()
    confidences, gradcam_maps = crop_gradcams(model, gradients, activations, tensor)
    if not gradcam_maps:
        return None, None, None
    ink = compute_ink_map(crop_rgb, white_point=white_point)
    conf_dict = {c: float(confidences[c]) for c in range(NUM_CLASSES)}
    result, attn_maps = compute_class_densities(ink, gradcam_maps, conf_dict)
    return result, ink, attn_maps


# --------------------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------------------
def annotate_crop(crop_rgb, result, attn_maps=None):
    """Annotate a crop (BGR, ready for cv2.imwrite): a per-class overlay marking WHERE the
    model detected each present class, plus a colour-matched text legend.

    attn_maps : {class_idx: HxW float [0,1]} normalised attention from compute_class_densities.
                With OVERLAY_MODE != "none", each present class is drawn in CLASS_COLORS. In
                "binary" MASK_MODE the tint flatly fills the thresholded region (what is
                counted); in "soft" MASK_MODE the tint is graded by attention, so overlapping
                classes blend and co-occurrence is visible. Outlines trace the core region
                (attention >= ATTENTION_THRESHOLD) in either mode.
    """
    bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR).copy()

    # --- spatial overlay: where each present class was detected ---
    if attn_maps is not None and OVERLAY_MODE != "none":
        present = [c for c in range(NUM_CLASSES)
                   if result["classes"][c]["present"] and c in attn_maps]
        if OVERLAY_MODE in ("tint", "both"):
            canvas = bgr.astype(np.float32)
            for c in present:
                if MASK_MODE == "soft":
                    w = attn_maps[c]                                             # graded tint
                else:
                    w = (attn_maps[c] >= ATTENTION_THRESHOLD).astype(np.float32)  # flat fill
                a = (OVERLAY_ALPHA * w)[:, :, None]
                canvas = canvas * (1.0 - a) + np.array(CLASS_COLORS[c], np.float32) * a
            bgr = np.clip(canvas, 0, 255).astype(np.uint8)
        if OVERLAY_MODE in ("outline", "both"):
            for c in present:
                core = (attn_maps[c] >= ATTENTION_THRESHOLD).astype(np.uint8)
                contours, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(bgr, contours, -1, CLASS_COLORS[c], 2, cv2.LINE_AA)

    # --- text legend (colour-matched to the overlay) ---
    def _label(text, org, color):
        cv2.putText(bgr, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(bgr, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    y = 24
    _label(f"printed area {result['printed_area']*100:5.1f}%", (8, y), (255, 255, 255))
    for c in range(NUM_CLASSES):
        m = result["classes"][c]
        if not m["present"]:
            continue
        y += 26
        _label(f"{CLASS_NAMES[c]}: cov {m['coverage']*100:4.1f}%  shr {m['share']*100:4.1f}%  ({m['conf']:.2f})",
               (8, y), CLASS_COLORS[c])
    return bgr


def csv_header():
    cols = ["crop_id", "x", "y", "w", "h", "printed_area"]
    for name in CLASS_NAMES:
        cols += [f"{name}_conf", f"{name}_coverage", f"{name}_share"]
    return cols


def csv_row(crop_id, x, y, result):
    row = [crop_id, x, y, WINDOW_SIZE, WINDOW_SIZE, round(result["printed_area"], 5)]
    for c in range(NUM_CLASSES):
        m = result["classes"][c]
        row += [round(m["conf"], 4), round(m["coverage_gated"], 5), round(m["share_gated"], 5)]
    return row


# --------------------------------------------------------------------------------------
# Driver: tile an image and score every crop
# --------------------------------------------------------------------------------------
def iter_tiles(H, W):
    ys = list(range(0, H - WINDOW_SIZE + 1, STEP_SIZE))
    if not ys or ys[-1] != H - WINDOW_SIZE:
        ys.append(H - WINDOW_SIZE)
    xs = list(range(0, W - WINDOW_SIZE + 1, STEP_SIZE))
    if not xs or xs[-1] != W - WINDOW_SIZE:
        xs.append(W - WINDOW_SIZE)
    for y in ys:
        for x in xs:
            yield x, y


def run_on_image(image_path, white_point=WHITE_POINT):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    crops_dir = os.path.join(OUTPUT_DIR, "crops")
    ink_dir = os.path.join(OUTPUT_DIR, "ink")
    if SAVE_ANNOTATED_CROPS:
        os.makedirs(crops_dir, exist_ok=True)
    if SAVE_INK_MAPS:
        os.makedirs(ink_dir, exist_ok=True)

    model = init_model()
    gradients, activations = register_gradcam_hooks(model)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not load image at {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # A single global white point for the whole scan (see estimate_white_point).
    if white_point is None:
        white_point = estimate_white_point(img)
        print(f"Auto white point (global, p{WHITE_POINT_PERCENTILE:.0f} of darkest channel): {white_point:.1f}")
    else:
        print(f"White point (configured): {white_point:.1f}")

    H, W = img.shape[:2]
    pad_h = (WINDOW_SIZE - H % WINDOW_SIZE) % WINDOW_SIZE
    pad_w = (WINDOW_SIZE - W % WINDOW_SIZE) % WINDOW_SIZE
    if pad_h or pad_w:
        img = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        H, W = img.shape[:2]

    tiles = list(iter_tiles(H, W))
    if MAX_CROPS is not None:
        tiles = tiles[:MAX_CROPS]
    print(f"Scoring {len(tiles)} crops of {WINDOW_SIZE}px over a {W}x{H} image...")

    results = []
    for crop_id, (x, y) in enumerate(tqdm(tiles, desc="Crops")):
        crop = img[y:y + WINDOW_SIZE, x:x + WINDOW_SIZE]
        result, ink, attn_maps = analyze_crop(model, gradients, activations, transform, crop, white_point)
        if result is None:
            continue
        results.append({"crop_id": crop_id, "x": x, "y": y, **result})

        if SAVE_ANNOTATED_CROPS:
            cv2.imwrite(os.path.join(crops_dir, f"crop_{crop_id:05d}_{x}_{y}.png"),
                        annotate_crop(crop, result, attn_maps))
        if SAVE_INK_MAPS:
            cv2.imwrite(os.path.join(ink_dir, f"ink_{crop_id:05d}_{x}_{y}.png"),
                        np.uint8(255 * ink))

    csv_path = os.path.join(OUTPUT_DIR, "class_density.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(csv_header())
        for r in results:
            w.writerow(csv_row(r["crop_id"], r["x"], r["y"], r))
    print(f"Wrote {csv_path} ({len(results)} rows).")
    if SAVE_ANNOTATED_CROPS:
        print(f"Annotated crops -> {crops_dir}")
    return results


# --------------------------------------------------------------------------------------
# Self-test: validate the metric math without the model
# --------------------------------------------------------------------------------------
def _selftest():
    # A 100x100 crop: left half solid black ink, right half white paper.
    crop = np.full((100, 100, 3), 255, dtype=np.uint8)
    crop[:, :50] = 0
    ink = compute_ink_map(crop, white_point=255, black_point=0)
    assert abs(ink.mean() - 0.5) < 1e-6, ink.mean()          # printed area == 50%
    assert abs(ink[:, :50].mean() - 1.0) < 1e-6              # black -> full ink
    assert abs(ink[:, 50:].mean() - 0.0) < 1e-6              # white -> no ink

    # Class 0 attends to the (inked) left half, class 1 to the (blank) right half.
    cam_left = np.zeros((100, 100), np.float32); cam_left[:, :50] = 1.0
    cam_right = np.zeros((100, 100), np.float32); cam_right[:, 50:] = 1.0
    res, attn = compute_class_densities(
        ink, {0: cam_left, 1: cam_right}, {0: 0.99, 1: 0.99},
        attention_threshold=0.5, conf_threshold=0.5, mask_mode="binary")
    core0 = attn[0] >= 0.5
    assert core0[:, :50].all() and not core0[:, 50:].any()   # attention marks the attended half
    assert abs(res["printed_area"] - 0.5) < 1e-6
    # class 0 == the inked half: coverage 50% of crop, 100% of ink
    assert abs(res["classes"][0]["coverage"] - 0.5) < 1e-6, res["classes"][0]
    assert abs(res["classes"][0]["share"] - 1.0) < 1e-6, res["classes"][0]
    # class 1 sits on blank paper: no printed area attributed to it
    assert abs(res["classes"][1]["coverage"] - 0.0) < 1e-6, res["classes"][1]
    assert abs(res["classes"][1]["share"] - 0.0) < 1e-6, res["classes"][1]

    # Confidence gating: low-confidence class -> zeroed.
    res2, _ = compute_class_densities(ink, {0: cam_left}, {0: 0.10}, conf_threshold=0.5)
    assert res2["classes"][0]["coverage"] > 0
    assert res2["classes"][0]["coverage_gated"] == 0.0

    # MASK_MODE: soft weighting counts sub-threshold attention that binary thresholding drops.
    # A 20x20 peak (attn=1) inside a broad attn=0.4 field, over fully-inked paper.
    cam_peak = np.full((100, 100), 0.4, np.float32); cam_peak[:20, :20] = 1.0
    solid = np.ones((100, 100), np.float32)
    r_bin, _ = compute_class_densities(solid, {0: cam_peak}, {0: 0.99},
                                       attention_threshold=0.5, mask_mode="binary")
    r_soft, _ = compute_class_densities(solid, {0: cam_peak}, {0: 0.99},
                                        attention_threshold=0.5, mask_mode="soft")
    assert abs(r_bin["classes"][0]["coverage"] - 0.04) < 1e-6, r_bin["classes"][0]["coverage"]   # only the peak
    assert abs(r_soft["classes"][0]["coverage"] - 0.424) < 1e-6, r_soft["classes"][0]["coverage"] # peak + field
    assert r_soft["classes"][0]["coverage"] > r_bin["classes"][0]["coverage"]

    # Global white point: estimate paper white from a mostly-white field with sparse ink.
    field = np.full((100, 100, 3), 250, np.uint8)
    field[::25, ::25] = 0                                     # sparse ink dots (~0.16% of area)
    wp = estimate_white_point(field)
    assert wp >= 249, wp                                      # not dragged down by the dots
    ink_field = compute_ink_map(field, white_point=wp, black_point=0)
    assert ink_field.mean() < 0.05, ink_field.mean()         # only the sparse dots read as ink

    # A fully-inked crop scored with a GLOBAL white point reads ~100% printed -- the reason
    # the white point must be global, not estimated from a homogeneous crop.
    ink_black = compute_ink_map(np.zeros((100, 100, 3), np.uint8), white_point=wp, black_point=0)
    assert ink_black.mean() > 0.99, ink_black.mean()
    print("selftest OK")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        _selftest()
    else:
        run_on_image(LARGE_IMAGE_PATH)
