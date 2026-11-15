"""
confidence_map_gui.py
=====================
GUI version of confidence_map.py. Load a scan, drag a box over an area of interest, pick a model,
and classify: every WINDOW_SIZE tile in the box is classified and coloured by the model's confidence
(blue = low, red = high). Toggle which class's overlay is shown, redraw the box to test another area,
or switch models from the dropdown.
"""

import numpy as np
import cv2
import torch
from torchvision import transforms
from init_models import model_zoo

# ------------------------------ Config ------------------------------
LARGE_IMAGE_PATH = r"F:\PaperDataset+\Offset-Elektrophoto_01.tif"
MODELS = {                                             # dropdown: model_zoo key -> weights file
    "convnext_tiny": "models_paper/convnext_tiny_best_paper+_100-30-30_final.pth",
    "swint":         "models_paper/swint_best_paper+_100-30-30_final.pth",
    "efficientnet":  "models_paper/efficientnet_best_paper+_100-30-30_final.pth",
    "deit":          "models_paper/deit_best_paper+_100-30-30_final.pth",
    "mobilenet_v3":  "models_paper/mobilenet_v3_best_paper+_100-30-30_final.pth",
    "deepten":       "models_paper/deepten_best_paper+_100-30-30_final.pth",
    "dino":          "models_paper/dino_best_paper+_100-30-30_final.pth",
}
DEFAULT_MODEL = "convnext_tiny"
CLASS_NAMES = ["Dry-Toner", "Liquid-Toner", "Offset", "Inkjet"]

WINDOW_SIZE = 224          # tile size at native scan resolution (= map granularity)
MODEL_INPUT_SIZE = 224     # tiles resized to this for the model (224 = training size for all models)
MULTILABEL = True          # True -> sigmoid (independent per class); False -> softmax
BATCH_SIZE = 16
ALPHA = 0.5                # opacity of the confidence colour over the image
DISPLAY_MAX_DIM = 950      # size of the preview shown in the window

CONF_THRESHOLD = 0.5       # a tile counts as a technique when its confidence is >= this
# printed-area (ink) estimation -- same darkest-channel + white-point method as class_density_metric.py
WHITE_POINT = None         # grey level of blank paper; None = auto-estimate from the loaded image
WHITE_POINT_PERCENTILE = 99.0
BLACK_POINT = 0.0

NUM_CLASSES = len(CLASS_NAMES)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ------------------------------ Backend (no GUI) ------------------------------
def build_model(name):
    model = model_zoo[name](device, NUM_CLASSES)
    model.load_state_dict(torch.load(MODELS[name], map_location=device, weights_only=True))
    return model.eval()


def classify_region(model, region_bgr):
    """Tile a BGR region into WINDOW_SIZE tiles, classify each, return (NUM_CLASSES, gh, gw) confidences."""
    H, W = region_bgr.shape[:2]
    ph, pw = (-H) % WINDOW_SIZE, (-W) % WINDOW_SIZE
    if ph or pw:
        region_bgr = cv2.copyMakeBorder(region_bgr, 0, ph, 0, pw, cv2.BORDER_REFLECT)
        H, W = region_bgr.shape[:2]
    ys, xs = range(0, H, WINDOW_SIZE), range(0, W, WINDOW_SIZE)
    coords = [(i, j, y, x) for i, y in enumerate(ys) for j, x in enumerate(xs)]
    grid = np.zeros((NUM_CLASSES, H // WINDOW_SIZE, W // WINDOW_SIZE), np.float32)
    with torch.no_grad():
        for k in range(0, len(coords), BATCH_SIZE):
            batch = coords[k:k + BATCH_SIZE]
            tensors = []
            for (_, _, y, x) in batch:
                crop = cv2.cvtColor(region_bgr[y:y + WINDOW_SIZE, x:x + WINDOW_SIZE], cv2.COLOR_BGR2RGB)
                if MODEL_INPUT_SIZE != WINDOW_SIZE:
                    crop = cv2.resize(crop, (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), interpolation=cv2.INTER_AREA)
                tensors.append(_tf(np.ascontiguousarray(crop)))
            logits = model(torch.stack(tensors).to(device))
            probs = torch.sigmoid(logits) if MULTILABEL else torch.softmax(logits, dim=1)
            probs = probs.cpu().numpy()
            for n, (i, j, _, _) in enumerate(batch):
                grid[:, i, j] = probs[n]
    return grid


def estimate_white_point(img_bgr, percentile=WHITE_POINT_PERCENTILE):
    """Grey level of blank paper (darkest channel), estimated once from the whole image."""
    return float(np.percentile(img_bgr.min(axis=2), percentile))


def compute_ink_map(region_bgr, white_point):
    """Per-pixel printed-area coverage in [0,1] (darkest channel, white-point corrected) -- from
    class_density_metric.py. Its mean over a region is that region's printed area."""
    gray = region_bgr.min(axis=2).astype(np.float32)
    denom = max(white_point - BLACK_POINT, 1.0)
    return np.clip((white_point - gray) / denom, 0.0, 1.0)


# ------------------------------ GUI ------------------------------
def run_gui():
    import os
    import tkinter as tk
    from tkinter import ttk, filedialog
    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title("Print-technique confidence viewer")

    models_cache = {}
    state = {"full": None, "preview": None, "scale": 1.0, "pv_w": 400, "pv_h": 400,
             "white_point": None, "sel": None, "grid": None, "rect": None, "start": None}

    # --- controls ---
    top = ttk.Frame(root, padding=6); top.pack(side="top", fill="x")
    ttk.Button(top, text="Load image…", command=lambda: on_load()).pack(side="left", padx=(0, 10))
    ttk.Label(top, text="Model:").pack(side="left")
    model_var = tk.StringVar(value=DEFAULT_MODEL)
    combo = ttk.Combobox(top, textvariable=model_var, values=list(MODELS), state="readonly", width=14)
    combo.pack(side="left", padx=(2, 10))
    ttk.Button(top, text="Classify selection", command=lambda: classify()).pack(side="left")
    status = tk.StringVar(value="Loading…")
    ttk.Label(top, textvariable=status).pack(side="left", padx=12)

    row = ttk.Frame(root, padding=(6, 0)); row.pack(side="top", fill="x")
    ttk.Label(row, text="Show:").pack(side="left")
    show_var = tk.IntVar(value=-1)
    ttk.Radiobutton(row, text="Original", variable=show_var, value=-1, command=lambda: render()).pack(side="left")
    for c, name in enumerate(CLASS_NAMES):
        ttk.Radiobutton(row, text=name, variable=show_var, value=c, command=lambda: render()).pack(side="left")

    mid = ttk.Frame(root); mid.pack(side="top", fill="both", expand=True)
    canvas = tk.Canvas(mid, width=state["pv_w"], height=state["pv_h"], cursor="tcross", highlightthickness=0)
    canvas.pack(side="left", anchor="nw")
    results_var = tk.StringVar(value="")
    ttk.Label(mid, textvariable=results_var, justify="left", anchor="nw",
              font=("Consolas", 10), padding=8).pack(side="left", fill="y")
    photo_holder = {"img": None}
    img_id = canvas.create_image(0, 0, anchor="nw")

    def render():
        if state["preview"] is None:
            return
        disp = state["preview"].copy()
        cls = show_var.get()
        if cls >= 0 and state["grid"] is not None and state["sel"] is not None:
            x0, y0, x1, y1 = state["sel"]
            reg = disp[y0:y1, x0:x1].astype(np.float32)
            if reg.size:
                conf = cv2.resize(state["grid"][cls], (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
                heat = cv2.applyColorMap(np.uint8(255 * np.clip(conf, 0, 1)), cv2.COLORMAP_JET).astype(np.float32)
                disp[y0:y1, x0:x1] = np.clip(ALPHA * heat + (1 - ALPHA) * reg, 0, 255).astype(np.uint8)
        photo_holder["img"] = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)))
        canvas.itemconfig(img_id, image=photo_holder["img"])
        if state["rect"] is not None:
            canvas.tag_raise(state["rect"])

    def clamp(v, lo, hi):
        return max(lo, min(hi, v))

    def on_press(e):
        state["start"] = (clamp(e.x, 0, state["pv_w"]), clamp(e.y, 0, state["pv_h"]))
        state["grid"] = None                     # drop the previous overlay when starting a new box
        results_var.set("")
        if state["rect"] is None:
            state["rect"] = canvas.create_rectangle(0, 0, 0, 0, outline="yellow", width=2)
        render()

    def on_drag(e):
        if state["start"] is None:
            return
        x0, y0 = state["start"]
        canvas.coords(state["rect"], x0, y0, clamp(e.x, 0, state["pv_w"]), clamp(e.y, 0, state["pv_h"]))

    def on_release(e):
        if state["start"] is None:
            return
        x0, y0 = state["start"]
        x1, y1 = clamp(e.x, 0, state["pv_w"]), clamp(e.y, 0, state["pv_h"])
        state["start"] = None
        x0, x1 = sorted((x0, x1)); y0, y1 = sorted((y0, y1))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        state["sel"] = (x0, y0, x1, y1)
        canvas.coords(state["rect"], x0, y0, x1, y1)

    def get_model(name):
        if name not in models_cache:
            models_cache[name] = build_model(name)
        return models_cache[name]

    def classify():
        if state["full"] is None:
            status.set("Load an image first."); return
        if state["sel"] is None:
            status.set("Draw a selection box first."); return
        status.set(f"Processing with {model_var.get()}…"); root.update_idletasks()
        try:
            model = get_model(model_var.get())
        except Exception as ex:
            status.set(f"Model load failed: {ex}"); return
        x0, y0, x1, y1 = state["sel"]
        sc = state["scale"]
        region = state["full"][int(y0 / sc):int(y1 / sc), int(x0 / sc):int(x1 / sc)]
        if region.size == 0:
            status.set("Empty selection."); return
        grid = classify_region(model, region)
        state["grid"] = grid

        # Printed-area (ink) estimate for the whole selection, and per-technique attribution from the
        # per-tile classification (no Grad-CAM): a tile counts for a technique when conf >= CONF_THRESHOLD.
        ink = compute_ink_map(region, state["white_point"])
        printed_area = float(ink.mean())
        rh, rw = ink.shape
        ink_sum = float(ink.sum()) + 1e-8
        gate = (grid >= CONF_THRESHOLD).astype(np.float32)
        lines = [f"{printed_area * 100:.1f}% printed", ""]
        for c in range(NUM_CLASSES):
            mask = cv2.resize(gate[c], (rw, rh), interpolation=cv2.INTER_NEAREST)
            inked = ink * mask
            lines.append(f"{CLASS_NAMES[c]:<13} "
                         f"coverage {inked.mean() * 100:5.1f}%")
        results_var.set("\n".join(lines))

        means = grid.reshape(NUM_CLASSES, -1).mean(1)
        show_var.set(int(means.argmax()))   # jump to most confident class
        status.set("  ".join(f"{CLASS_NAMES[c]} {means[c]:.2f}" for c in range(NUM_CLASSES)))
        render()

    def set_image(path):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            status.set(f"Could not load {path}"); return
        H0, W0 = img.shape[:2]
        sc = min(1.0, DISPLAY_MAX_DIM / max(H0, W0))
        pv = cv2.resize(img, (int(W0 * sc), int(H0 * sc)), interpolation=cv2.INTER_AREA)
        wp = WHITE_POINT if WHITE_POINT is not None else estimate_white_point(img)
        state.update(full=img, preview=pv, scale=sc, pv_w=pv.shape[1], pv_h=pv.shape[0],
                     sel=None, grid=None, white_point=wp)
        canvas.config(width=pv.shape[1], height=pv.shape[0])
        if state["rect"] is not None:
            canvas.delete(state["rect"]); state["rect"] = None
        show_var.set(-1)
        results_var.set("")
        root.title(f"Print-technique confidence viewer — {os.path.basename(path)}")
        status.set(f"{os.path.basename(path)} ({W0}x{H0}) — drag a box, then Classify.")
        render()

    def on_load():
        path = filedialog.askopenfilename(
            title="Open scan",
            filetypes=[("Images", "*.tif *.tiff *.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")])
        if path:
            status.set("Loading…"); root.update_idletasks()
            set_image(path)

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_release)
    combo.bind("<<ComboboxSelected>>", lambda e: state["sel"] and classify())  # re-run on model switch

    print("Loading image…")
    set_image(LARGE_IMAGE_PATH)
    root.mainloop()


if __name__ == "__main__":
    run_gui()
