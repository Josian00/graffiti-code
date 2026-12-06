"""
class_density_metric_convnext.py
================================
ConvNeXt-Tiny variant of class_density_metric.py.

Same metric, same outputs -- for every 224x224 crop it reports, per print technique, how densely
that technique covers the crop -- but the "where is this technique" signal comes from Grad-CAM on a
ConvNeXt-Tiny classifier (gradients through the last conv block) instead of the Swin attention path.

ConvNeXt-Tiny was trained on 224px crops and (unlike Swin) does not transfer to other input sizes,
so this variant tiles at 224px AT NATIVE SCAN RESOLUTION -- the model sees the halftone at exactly
the scale it learned, with no resizing.

Because Grad-CAM on a convolutional stack (a full backward pass per class) is heavier than reading
Swin's attention, this version is built for throughput and exposes knobs to trade accuracy for speed:

    BATCH_SIZE          crops per GPU pass          -> big speedup, no accuracy cost
    MODEL_INPUT_SIZE    model input size            -> keep None: feed the native 224px window (ConvNeXt's
                                                       training scale); resizing changes that scale, discouraged
    ONLY_PRESENT_CLASSES  skip Grad-CAM for classes the model says are absent in the whole batch
                                                    -> speedup, no accuracy cost (they score 0 anyway)
    USE_AMP             mixed-precision forward      -> off by default (no speedup measured here for
                                                       ConvNeXt-Tiny@224; may help on other GPUs)

The ink map, coverage/share, confidence gating, overlays and CSV are identical to the Swin version.

Run:
    python class_density_metric_convnext.py            # process LARGE_IMAGE_PATH
    python class_density_metric_convnext.py selftest   # validate the metric math, no model
(or point main.py at this module: `import class_density_metric_convnext as cdm`.)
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
from torchvision.models import convnext
from tqdm import tqdm

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
LARGE_IMAGE_PATH = r"F:\PaperDataset+\Offset-Elektrophoto_01.tif"
MODEL_STATE_DICT_PATH = "models_paper/convnext_tiny_best_paper+_100-30-30_final.pth"
OUTPUT_DIR = "class_density_convnext_out"

NUM_CLASSES = 4
CLASS_NAMES = ["Dry-Toner", "Liquid-Toner", "Offset", "Inkjet"]

# ConvNeXt-Tiny was trained on 224px crops and does not transfer to other input sizes, so we tile at
# 224px *at native scan resolution* -- the model sees the halftone at exactly the scale it learned
# (no resizing). STEP_SIZE == WINDOW_SIZE -> non-overlapping tiles.
WINDOW_SIZE = 224
STEP_SIZE = 224

# --- Metric parameters -----------------------------------------------------------------
ATTENTION_THRESHOLD = 0.5
CONF_THRESHOLD = 0.5
MASK_MODE = "binary"        # "binary" | "soft"  (see class_density_metric.py for the difference)

# --- Runtime / speed knobs -------------------------------------------------------------
# Set for throughput; relax the ones marked "accuracy" for maximum fidelity.
BATCH_SIZE = 8              # crops run through the model together (free speedup; raise until VRAM-bound)
MODEL_INPUT_SIZE = None      # None = feed the native WINDOW_SIZE (224px) crop, ConvNeXt's training scale.
                            #   A different value RESIZES the crop, changing the halftone scale the model
                            #   was trained on -- discouraged for this texture task; leave as None.
ONLY_PRESENT_CLASSES = True # skip Grad-CAM for classes absent across the whole batch (no accuracy cost)
USE_AMP = False            # mixed-precision (fp16) forward on CUDA. Measured as NO speedup for
                           #   ConvNeXt-Tiny@224 here, so off by default; may help on other GPUs.  [accuracy]

# --- White point / tonal correction ----------------------------------------------------
WHITE_POINT = None
WHITE_POINT_PERCENTILE = 99.0
BLACK_POINT = 0.0

# --- Overlay / annotation --------------------------------------------------------------
CLASS_COLORS = {
    0: (0, 200, 0),      # Dry-Toner    - green
    1: (255, 170, 0),    # Liquid-Toner - azure
    2: (0, 0, 255),      # Offset       - red
    3: (255, 0, 255),    # Inkjet       - magenta
}
OVERLAY_MODE = "outline"   # "outline" | "tint" | "both" | "none"
OVERLAY_ALPHA = 0.35

SAVE_ANNOTATED_CROPS = True
SAVE_INK_MAPS = False
MAX_CROPS = None

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True   # tune conv kernels for the fixed input size (helps ConvNeXt)

_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# --------------------------------------------------------------------------------------
# Printed-area (ink) map  --  identical to the Swin version
# --------------------------------------------------------------------------------------
def compute_ink_map(crop_rgb, white_point=None, black_point=BLACK_POINT):
    """Per-pixel printed-area coverage in [0, 1] (1 == full ink): darkest channel, white-corrected."""
    gray = crop_rgb.min(axis=2).astype(np.float32)
    wp = np.percentile(gray, WHITE_POINT_PERCENTILE) if white_point is None else float(white_point)
    denom = max(wp - black_point, 1.0)
    return np.clip((wp - gray) / denom, 0.0, 1.0)


def estimate_white_point(img_rgb, percentile=WHITE_POINT_PERCENTILE):
    """Global unprinted-paper grey level (apply once to the whole scan)."""
    return float(np.percentile(img_rgb.min(axis=2), percentile))


def compute_class_densities(ink, gradcam_maps, confidences,
                            attention_threshold=ATTENTION_THRESHOLD,
                            conf_threshold=CONF_THRESHOLD, mask_mode=None):
    """Combine the ink map with per-class Grad-CAM into density metrics.

    gradcam_maps may omit classes (e.g. skipped by ONLY_PRESENT_CLASSES); those score 0.
    Returns (result, attn_maps) exactly like the Swin version.
    """
    if mask_mode is None:
        mask_mode = MASK_MODE
    printed_area = float(ink.mean())
    ink_sum = float(ink.sum()) + 1e-8
    classes, attn_maps = {}, {}
    for c in range(NUM_CLASSES):
        conf = float(confidences.get(c, 0.0))
        present = conf >= conf_threshold
        cam = gradcam_maps.get(c)
        if cam is None:
            classes[c] = {"conf": conf, "present": bool(present),
                          "coverage": 0.0, "share": 0.0,
                          "coverage_gated": 0.0, "share_gated": 0.0}
            continue
        cam_norm = cam / (float(cam.max()) + 1e-8)
        attn_maps[c] = cam_norm
        weight = cam_norm if mask_mode == "soft" else (cam_norm >= attention_threshold).astype(np.float32)
        inked = ink * weight
        coverage = float(inked.mean())
        share = float(inked.sum() / ink_sum)
        classes[c] = {"conf": conf, "present": bool(present),
                      "coverage": coverage, "share": share,
                      "coverage_gated": coverage if present else 0.0,
                      "share_gated": share if present else 0.0}
    return {"printed_area": printed_area, "classes": classes}, attn_maps


# --------------------------------------------------------------------------------------
# Model + batched Grad-CAM  (ConvNeXt-Tiny; target = last CNBlock, channels-first, no reshape)
# --------------------------------------------------------------------------------------
def init_model():
    model = convnext.convnext_tiny(weights=None)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, NUM_CLASSES)
    try:
        model.load_state_dict(torch.load(MODEL_STATE_DICT_PATH, map_location=device, weights_only=True))
    except Exception as e:
        print(f"Warning: could not load weights ({e}). Using random/none init.")
    # Freeze parameters: Grad-CAM only needs gradients at the target layer (reached because the
    # batch input requires grad), so we skip computing gradients for the ~28M model parameters.
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device).eval()


def register_gradcam_hooks(model):
    """Hook the last CNBlock; return (gradients, activations) buffers."""
    gradients, activations = [], []

    def save_gradient(module, grad_input, grad_output):
        gradients.append(grad_output[0].detach() if isinstance(grad_output, tuple) else grad_output.detach())

    def save_activation(module, inp, output):
        activations.append(output[0].detach() if isinstance(output, tuple) else output.detach())

    target_layer = model.features[-1][-1]
    target_layer.register_forward_hook(save_activation)
    target_layer.register_full_backward_hook(save_gradient)
    return gradients, activations


def batch_gradcams(model, gradients, activations, batch_tensor, classes):
    """One forward over the whole batch + one backward per class.

    batch_tensor : [B, 3, S, S] with requires_grad=True.
    classes      : iterable of class indices to compute Grad-CAM for.
    Returns (confidences[B, K] np, {class_idx: [B, WINDOW, WINDOW] np}).
    """
    activations.clear()
    with torch.autocast(device_type=device.type, enabled=(USE_AMP and device.type == "cuda")):
        logits = model(batch_tensor)                                   # [B, K]
    confidences = torch.sigmoid(logits.detach().float()).cpu().numpy()  # [B, K]
    if not activations:
        return confidences, {}

    act = activations[0].float()                                       # [B, C, h, w]
    classes = list(classes)
    cams = {}
    for i, c in enumerate(classes):
        gradients.clear()
        if batch_tensor.grad is not None:
            batch_tensor.grad = None
        # sum over the batch: sample b's logit depends only on sample b's activations, so the
        # captured gradient is the per-sample Grad-CAM gradient for every crop at once.
        logits[:, c].sum().backward(retain_graph=(i < len(classes) - 1))
        grad = gradients[0].float()                                    # [B, C, h, w]
        weights = grad.mean(dim=(2, 3), keepdim=True)                  # [B, C, 1, 1]
        cam = torch.relu((weights * act).sum(dim=1))                   # [B, h, w]
        cam = cam.cpu().numpy()
        cams[c] = np.stack([cv2.resize(cam[b], (WINDOW_SIZE, WINDOW_SIZE)) for b in range(cam.shape[0])])
    return confidences, cams


def _preprocess(crop_rgb):
    x = crop_rgb
    if MODEL_INPUT_SIZE and MODEL_INPUT_SIZE != crop_rgb.shape[0]:
        x = cv2.resize(crop_rgb, (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), interpolation=cv2.INTER_AREA)
    return _transform(np.ascontiguousarray(x))


# --------------------------------------------------------------------------------------
# Output helpers  --  identical to the Swin version
# --------------------------------------------------------------------------------------
def annotate_crop(crop_rgb, result, attn_maps=None):
    """Draw per-class detection regions + a colour-matched text legend on the crop (BGR)."""
    bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR).copy()

    if attn_maps is not None and OVERLAY_MODE != "none":
        present = [c for c in range(NUM_CLASSES)
                   if result["classes"][c]["present"] and c in attn_maps]
        if OVERLAY_MODE in ("tint", "both"):
            canvas = bgr.astype(np.float32)
            for c in present:
                w = attn_maps[c] if MASK_MODE == "soft" else (attn_maps[c] >= ATTENTION_THRESHOLD).astype(np.float32)
                a = (OVERLAY_ALPHA * w)[:, :, None]
                canvas = canvas * (1.0 - a) + np.array(CLASS_COLORS[c], np.float32) * a
            bgr = np.clip(canvas, 0, 255).astype(np.uint8)
        if OVERLAY_MODE in ("outline", "both"):
            for c in present:
                core = (attn_maps[c] >= ATTENTION_THRESHOLD).astype(np.uint8)
                contours, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(bgr, contours, -1, CLASS_COLORS[c], 2, cv2.LINE_AA)

    # scale text to the crop so labels fit small (224px) windows as well as large ones
    s = bgr.shape[0] / 560.0
    fs = 0.55 * s
    outline = max(1, int(round(3 * s)))
    x0 = max(2, int(round(8 * s)))
    y = int(round(24 * s))
    dy = max(1, int(round(26 * s)))

    def _label(text, org, color):
        cv2.putText(bgr, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), outline, cv2.LINE_AA)
        cv2.putText(bgr, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, color, 1, cv2.LINE_AA)

    _label(f"printed area {result['printed_area']*100:5.1f}%", (x0, y), (255, 255, 255))
    for c in range(NUM_CLASSES):
        m = result["classes"][c]
        if not m["present"]:
            continue
        y += dy
        _label(f"{CLASS_NAMES[c]}: cov {m['coverage']*100:4.1f}%  shr {m['share']*100:4.1f}%  ({m['conf']:.2f})",
               (x0, y), CLASS_COLORS[c])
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


def iter_tiles(H, W):
    ys = list(range(0, H - WINDOW_SIZE + 1, STEP_SIZE))
    if not ys or ys[-1] != H - WINDOW_SIZE:
        ys.append(H - WINDOW_SIZE)
    xs = list(range(0, W - WINDOW_SIZE + 1, STEP_SIZE))
    if not xs or xs[-1] != W - WINDOW_SIZE:
        xs.append(W - WINDOW_SIZE)
    return [(x, y) for y in ys for x in xs]


# --------------------------------------------------------------------------------------
# Driver: tile an image and score every crop, in batches
# --------------------------------------------------------------------------------------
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

    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not load image at {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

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

    tiles = iter_tiles(H, W)
    if MAX_CROPS is not None:
        tiles = tiles[:MAX_CROPS]
    print(f"Scoring {len(tiles)} crops of {WINDOW_SIZE}px (batch {BATCH_SIZE}, "
          f"model input {MODEL_INPUT_SIZE or WINDOW_SIZE}px) over a {W}x{H} image...")

    results = []
    for start in tqdm(range(0, len(tiles), BATCH_SIZE), desc="Batches"):
        batch_tiles = tiles[start:start + BATCH_SIZE]
        crops = [np.ascontiguousarray(img[y:y + WINDOW_SIZE, x:x + WINDOW_SIZE]) for (x, y) in batch_tiles]
        batch_tensor = torch.stack([_preprocess(c) for c in crops]).to(device).requires_grad_(True)

        # Forward once to get confidences, then decide which classes need a backward pass.
        activations.clear()
        with torch.autocast(device_type=device.type, enabled=(USE_AMP and device.type == "cuda")):
            logits = model(batch_tensor)
        conf = torch.sigmoid(logits.detach().float()).cpu().numpy()   # [B, K]
        if ONLY_PRESENT_CLASSES:
            todo = [c for c in range(NUM_CLASSES) if bool((conf[:, c] >= CONF_THRESHOLD).any())]
        else:
            todo = list(range(NUM_CLASSES))

        cams = {}
        if todo and activations:
            act = activations[0].float()
            for i, c in enumerate(todo):
                gradients.clear()
                if batch_tensor.grad is not None:
                    batch_tensor.grad = None
                logits[:, c].sum().backward(retain_graph=(i < len(todo) - 1))
                grad = gradients[0].float()
                weights = grad.mean(dim=(2, 3), keepdim=True)
                cam = torch.relu((weights * act).sum(dim=1)).cpu().numpy()   # [B, h, w]
                cams[c] = np.stack([cv2.resize(cam[b], (WINDOW_SIZE, WINDOW_SIZE)) for b in range(cam.shape[0])])
        del logits

        for b, (x, y) in enumerate(batch_tiles):
            crop_id = start + b
            gradcam_maps = {c: cams[c][b] for c in cams}
            ink = compute_ink_map(crops[b], white_point=white_point)
            conf_dict = {c: float(conf[b, c]) for c in range(NUM_CLASSES)}
            result, attn_maps = compute_class_densities(ink, gradcam_maps, conf_dict)
            results.append({"crop_id": crop_id, "x": x, "y": y, **result})
            if SAVE_ANNOTATED_CROPS:
                cv2.imwrite(os.path.join(crops_dir, f"crop_{crop_id:05d}_{x}_{y}.png"),
                            annotate_crop(crops[b], result, attn_maps))
            if SAVE_INK_MAPS:
                cv2.imwrite(os.path.join(ink_dir, f"ink_{crop_id:05d}_{x}_{y}.png"), np.uint8(255 * ink))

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
    crop = np.full((100, 100, 3), 255, dtype=np.uint8)
    crop[:, :50] = 0
    ink = compute_ink_map(crop, white_point=255, black_point=0)
    assert abs(ink.mean() - 0.5) < 1e-6, ink.mean()

    cam_left = np.zeros((100, 100), np.float32); cam_left[:, :50] = 1.0
    cam_right = np.zeros((100, 100), np.float32); cam_right[:, 50:] = 1.0
    res, attn = compute_class_densities(
        ink, {0: cam_left, 1: cam_right}, {0: 0.99, 1: 0.99, 2: 0.0, 3: 0.0},
        attention_threshold=0.5, conf_threshold=0.5, mask_mode="binary")
    assert abs(res["classes"][0]["coverage"] - 0.5) < 1e-6, res["classes"][0]
    assert abs(res["classes"][0]["share"] - 1.0) < 1e-6, res["classes"][0]
    assert abs(res["classes"][1]["coverage"] - 0.0) < 1e-6, res["classes"][1]
    assert res["classes"][2]["coverage"] == 0.0 and not res["classes"][2]["present"]  # absent class -> zero

    # Confidence gating.
    res2, _ = compute_class_densities(ink, {0: cam_left}, {0: 0.10}, conf_threshold=0.5)
    assert res2["classes"][0]["coverage"] > 0 and res2["classes"][0]["coverage_gated"] == 0.0

    # MASK_MODE soft vs binary.
    cam_peak = np.full((100, 100), 0.4, np.float32); cam_peak[:20, :20] = 1.0
    solid = np.ones((100, 100), np.float32)
    r_bin, _ = compute_class_densities(solid, {0: cam_peak}, {0: 0.99}, attention_threshold=0.5, mask_mode="binary")
    r_soft, _ = compute_class_densities(solid, {0: cam_peak}, {0: 0.99}, attention_threshold=0.5, mask_mode="soft")
    assert abs(r_bin["classes"][0]["coverage"] - 0.04) < 1e-6, r_bin["classes"][0]["coverage"]
    assert abs(r_soft["classes"][0]["coverage"] - 0.424) < 1e-6, r_soft["classes"][0]["coverage"]

    # Global white point.
    field = np.full((100, 100, 3), 250, np.uint8); field[::25, ::25] = 0
    wp = estimate_white_point(field)
    assert wp >= 249, wp
    assert compute_ink_map(field, white_point=wp).mean() < 0.05
    print("selftest OK")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        _selftest()
    else:
        run_on_image(LARGE_IMAGE_PATH)
