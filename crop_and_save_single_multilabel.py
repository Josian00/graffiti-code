import os
import torch
import pandas as pd
import random
import numpy as np
from PIL import Image, ImageDraw
from collections import defaultdict
from torchvision import transforms
from tqdm import tqdm
import csv

# Disable PIL's image size warning
Image.MAX_IMAGE_PIXELS = None

# === Settings ===
csv_file = "F:/PaperDataset/annotations.csv"
target_dir = "F:/paper_crops_30_validation_corrected_512"
prev_coords_log_path = "F:/paper_crops_100_corrected/crop_coordinates.txt"  # <-- change this
crop_size = (1024, 1024)
crops_per_image = 30
analyze = True  # Whether to save mask overlay images

activity_threshold = 5.0

# === Transforms (images go directly to tensor) ===
to_tensor = transforms.ToTensor()

# === Load CSV (no headers) ===
df = pd.read_csv(csv_file, header=None)  # assumes [image_path, class_names]
image_paths = df[0].tolist()
# Split multiple classes per image, separated by semicolon
class_lists = [str(x).replace(" ", "").split(";") for x in df[1].tolist()]

# === Build label mapping ===
unique_classes = sorted({cls for sublist in class_lists for cls in sublist})
label_to_idx = {cls: i for i, cls in enumerate(unique_classes)}

os.makedirs(target_dir, exist_ok=True)
metadata = []

# Store coordinates per image
crop_coords_per_image = defaultdict(list)

# === Function: Check for image activity ===
def is_active_crop(crop, threshold=activity_threshold, mode=None):
    gray_crop = crop.convert("L")
    if mode == "histogram":
        hist = gray_crop.histogram()
        hist_array = np.array(hist)
        hist_std = np.std(hist_array)
        result = hist_std > threshold
    else:
        entropy = gray_crop.entropy()
        result = entropy > threshold
    return result

# === Function: Check overlap (global and with previous crops) ===
def is_overlapping(new_box, existing_boxes, prev_boxes=None, image_id=None, min_iou=0.0):
    """
    Returns True if new_box overlaps with any box in:
      - existing_boxes: boxes from the current run (same image)
      - prev_boxes[image_id]: boxes from a previous run (same image)
    """
    all_boxes = []

    # Add current image's boxes
    if existing_boxes:
        all_boxes.extend(existing_boxes)

    # Add previous run boxes for the same image
    if prev_boxes and image_id in prev_boxes:
        all_boxes.extend(prev_boxes[image_id])

    if not all_boxes:
        return False

    new_box = np.array(new_box)
    boxes = np.array(all_boxes)

    xA = np.maximum(new_box[0], boxes[:, 0])
    yA = np.maximum(new_box[1], boxes[:, 1])
    xB = np.minimum(new_box[2], boxes[:, 2])
    yB = np.minimum(new_box[3], boxes[:, 3])

    inter_area = np.maximum(0, xB - xA) * np.maximum(0, yB - yA)
    boxA_area = (new_box[2] - new_box[0]) * (new_box[3] - new_box[1])
    boxB_areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

    ious = inter_area / (boxA_area + boxB_areas - inter_area + 1e-10)
    return np.any(ious > min_iou)



coords_log_path = os.path.join(target_dir, "crop_coordinates.txt")
coords_log = open(coords_log_path, "w")

# === Load previous crop coordinates (if any) ===
prev_coords_dict = defaultdict(list)

if os.path.exists(prev_coords_log_path):
    print(f"Loading previous crop coordinates from: {prev_coords_log_path}")
    with open(prev_coords_log_path, "r") as prev_log:
        for line in prev_log:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            _, left, top, right, bottom, cls_names = parts
            left, top, right, bottom = map(int, [left, top, right, bottom])
            image_id = os.path.splitext(os.path.basename(parts[0]))[0]  # extract base name
            prev_coords_dict[image_id].append((left, top, right, bottom))
else:
    print("No previous coordinate log found; starting fresh.")


counter = 0
for img_path, class_list in tqdm(zip(image_paths, class_lists), total=len(image_paths), desc="Saving crops"):
    try:
        full_img_path = os.path.join("F:/PaperDataset", img_path)
        with Image.open(full_img_path) as img:
            img = img.convert("RGB")
            w, h = img.size

            # Create multi-hot label vector
            label_vec = torch.zeros(len(label_to_idx), dtype=torch.float32)
            for c in class_list:
                if c in label_to_idx:
                    label_vec[label_to_idx[c]] = 1.0

            saved = 0
            coords = []

            # Define region of interest (ROI)
            ROI_LEFT = 1000
            ROI_TOP = 1000
            ROI_RIGHT = 18500
            ROI_BOTTOM = 26000

            # Crop within ROI
            while saved < crops_per_image:
                left = random.randint(ROI_LEFT, max(ROI_LEFT, ROI_RIGHT - crop_size[0]))
                top = random.randint(ROI_TOP, max(ROI_TOP, ROI_BOTTOM - crop_size[1]))
                right = left + crop_size[0]
                bottom = top + crop_size[1]

                if right > w or bottom > h:
                    continue

                crop = img.crop((left, top, right, bottom))
                box = (left, top, right, bottom)

                # Determine the image identifier (e.g., without extension)
                image_id = os.path.splitext(os.path.basename(img_path))[0]

                if is_active_crop(crop, mode="entropy") and not is_overlapping(box, coords, prev_boxes=prev_coords_dict, image_id=image_id):
                    crop_tensor = to_tensor(crop)
                    path = f"{target_dir}/crop_{counter:06d}.pt"
                    torch.save(crop_tensor, path)
                    metadata.append([path] + label_vec.tolist())
                    coords.append(box)
                    counter += 1
                    saved += 1

                    coords_log.write(f"{path},{left},{top},{right},{bottom},{'|'.join(class_list)}\n")

            # Save overlay for visualization
            if coords and analyze:
                mask = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                draw = ImageDraw.Draw(mask)
                for (l, t, r, b) in coords:
                    draw.rectangle([l, t, r, b], fill=(0, 255, 0, 100))
                composite = Image.alpha_composite(img.convert("RGBA"), mask)
                composite = composite.convert("RGB")
                composite.save(os.path.join(target_dir, f"overlay_{os.path.splitext(os.path.basename(img_path))[0]}.jpg"),
                               optimize=True, quality=10)

    except Exception as e:
        print(f"Failed to process {img_path}: {e}")

coords_log.close()

# === Save metadata as multi-label CSV ===
with open(f"{target_dir}/labels.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["path"] + unique_classes)
    writer.writerows(metadata)

print(f"✅ Done! Saved {len(metadata)} crops in '{target_dir}' with multi-label metadata.")
