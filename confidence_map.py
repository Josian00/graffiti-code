"""
confidence_map.py
=================
Slide a window over a scan, classify every tile, and for each class save a full-page overlay
coloured by the model's confidence for that class (blue = low, red = high). No Grad-CAM --
just the classification confidence per tile. Works with any model in init_models.py.
"""

import os
import numpy as np
import cv2
import torch
from torchvision import transforms
from tqdm import tqdm
from init_models import model_zoo

# ------------------------------ Config ------------------------------
LARGE_IMAGE_PATH = r"F:\PaperDataset+\Offset-Elektrophoto_01.tif"
MODEL_NAME = "convnext_tiny"                                              # any key in init_models.model_zoo
MODEL_STATE_DICT_PATH = "models_paper/convnext_tiny_best_paper+_100-30-30_final.pth"
OUTPUT_DIR = "confidence_map_out"
CLASS_NAMES = ["Dry-Toner", "Liquid-Toner", "Offset", "Inkjet"]

WINDOW_SIZE = 224          # tile size at native scan resolution (= map granularity)
MODEL_INPUT_SIZE = 224     # tiles are resized to this for the model (224 = the training size for all models)
MULTILABEL = True          # True -> sigmoid (independent per class); False -> softmax
BATCH_SIZE = 16
ALPHA = 0.5                # opacity of the confidence colour over the image
DISPLAY_MAX_DIM = 2000     # longest side of the saved overlays (None = full resolution)

NUM_CLASSES = len(CLASS_NAMES)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model = model_zoo[MODEL_NAME](device, NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_STATE_DICT_PATH, map_location=device, weights_only=True))
    model.eval()

    img = cv2.imread(LARGE_IMAGE_PATH, cv2.IMREAD_COLOR)          # BGR
    if img is None:
        raise FileNotFoundError(LARGE_IMAGE_PATH)
    # pad to a whole number of tiles so the grid is regular
    H, W = img.shape[:2]
    ph, pw = (-H) % WINDOW_SIZE, (-W) % WINDOW_SIZE
    if ph or pw:
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT)
        H, W = img.shape[:2]

    ys = range(0, H, WINDOW_SIZE)
    xs = range(0, W, WINDOW_SIZE)
    coords = [(i, j, y, x) for i, y in enumerate(ys) for j, x in enumerate(xs)]
    grid = np.zeros((NUM_CLASSES, H // WINDOW_SIZE, W // WINDOW_SIZE), np.float32)  # one confidence/tile

    print(f"Classifying {len(coords)} tiles of {WINDOW_SIZE}px with '{MODEL_NAME}' over {W}x{H}...")
    with torch.no_grad():
        for k in tqdm(range(0, len(coords), BATCH_SIZE)):
            batch = coords[k:k + BATCH_SIZE]
            tensors = []
            for (_, _, y, x) in batch:
                crop = cv2.cvtColor(img[y:y + WINDOW_SIZE, x:x + WINDOW_SIZE], cv2.COLOR_BGR2RGB)
                if MODEL_INPUT_SIZE != WINDOW_SIZE:
                    crop = cv2.resize(crop, (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), interpolation=cv2.INTER_AREA)
                tensors.append(_tf(np.ascontiguousarray(crop)))
            logits = model(torch.stack(tensors).to(device))
            probs = torch.sigmoid(logits) if MULTILABEL else torch.softmax(logits, dim=1)
            probs = probs.cpu().numpy()
            for n, (i, j, _, _) in enumerate(batch):
                grid[:, i, j] = probs[n]

    # base image for the overlays (downscaled for manageable output)
    if DISPLAY_MAX_DIM and max(H, W) > DISPLAY_MAX_DIM:
        s = DISPLAY_MAX_DIM / max(H, W)
        base = cv2.resize(img, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
    else:
        base = img
    bh, bw = base.shape[:2]
    base_f = base.astype(np.float32)

    for c in range(NUM_CLASSES):
        conf = cv2.resize(grid[c], (bw, bh), interpolation=cv2.INTER_NEAREST)     # solid colour per tile
        heat = cv2.applyColorMap(np.uint8(255 * np.clip(conf, 0, 1)), cv2.COLORMAP_JET).astype(np.float32)
        overlay = ALPHA * heat + (1 - ALPHA) * base_f
        out = os.path.join(OUTPUT_DIR, f"conf_{MODEL_NAME}_{CLASS_NAMES[c]}.jpg")
        cv2.imwrite(out, np.clip(overlay, 0, 255).astype(np.uint8))
        print(f"saved {out}   (mean conf {grid[c].mean():.2f})")


if __name__ == "__main__":
    main()
