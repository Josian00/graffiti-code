import os
import sys
import threading
import io
import time
from queue import Queue
from dataclasses import dataclass
from typing import List, Tuple

import torch
import pandas as pd
import random
import numpy as np
from PIL import Image, ImageDraw
from collections import defaultdict
from torchvision import transforms
import csv
import PySimpleGUI as sg

Image = Image

# Small helper to convert PIL image to PNG bytes for PySimpleGUI Image element
def pil_to_bytes(img: Image.Image, maxsize: Tuple[int,int]=None):
    if maxsize:
        img = img.copy()
        img.thumbnail(maxsize)
    bio = io.BytesIO()
    img.save(bio, format="PNG")
    return bio.getvalue()


# File-like writer that pushes text to a queue
class QueueWriter:
    def __init__(self, queue: Queue):
        self.queue = queue
    def write(self, text):
        if text:
            self.queue.put(('text', text))
    def flush(self):
        pass


@dataclass
class CropConfig:
    csv_file: str = "F:/PaperDataset/annotations.csv"
    target_dir: str = "F:/paper_crops_30_validation_corrected_512"
    prev_coords_log_path: str = "F:/paper_crops_100_corrected/crop_coordinates.txt"
    crop_width: int = 1024
    crop_height: int = 1024
    crops_per_image: int = 30
    analyze: bool = True
    savejpg: bool = True
    activity_threshold: float = 5.0
    roi_left: int = 1000
    roi_top: int = 1000
    roi_right: int = 18500
    roi_bottom: int = 26000
    max_preview_size: Tuple[int,int] = (512, 512)


# Utility functions (same behavior as original)

def is_active_crop(crop: Image.Image, threshold: float, mode=None):
    gray_crop = crop.convert("L")
    if mode == "histogram":
        hist = gray_crop.histogram()
        hist_array = np.array(hist)
        hist_std = np.std(hist_array)
        return hist_std > threshold
    else:
        entropy = gray_crop.entropy()
        return entropy > threshold


def is_overlapping(new_box, existing_boxes, prev_boxes=None, image_id=None, min_iou=0.0):
    all_boxes = []
    if existing_boxes:
        all_boxes.extend(existing_boxes)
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


# Background worker
def worker_run(cfg: CropConfig, queue: Queue, stop_event: threading.Event):
    Image.MAX_IMAGE_PIXELS = None
    # redirect prints to queue
    old_stdout = sys.stdout
    sys.stdout = QueueWriter(queue)
    os.makedirs(cfg.target_dir, exist_ok=True)
    try:
        # Load CSV
        df = pd.read_csv(cfg.csv_file, header=None)
        image_paths = df[0].tolist()
        class_lists = [str(x).replace(" ", "").split(";") for x in df[1].tolist()]
        unique_classes = sorted({cls for sublist in class_lists for cls in sublist})
        if unique_classes.__len__() < 4:
            unique_classes= ['Dry-Toner-Xerograhy','Liquid-Toner-Xerography','Wet-Offset(Security)','Drop-On-Demand-Inkjet']

        label_to_idx = {cls: i for i, cls in enumerate(unique_classes)}
        metadata = []
        crop_coords_per_image = defaultdict(list)

        # load prev coords
        prev_coords_dict = defaultdict(list)
        if os.path.exists(cfg.prev_coords_log_path):
            with open(cfg.prev_coords_log_path, "r") as prev_log:
                for line in prev_log:
                    parts = line.strip().split(",")
                    if len(parts) < 6:
                        continue
                    imgpath = parts[0]
                    left, top, right, bottom = map(int, parts[1:5])
                    image_id = os.path.splitext(os.path.basename(imgpath))[0]
                    prev_coords_dict[image_id].append((left, top, right, bottom))

        coords_log_path = os.path.join(cfg.target_dir, "crop_coordinates.txt")
        coords_log = open(coords_log_path, "w")

        to_tensor = transforms.ToTensor()
        counter = 0

        for img_path, class_list in zip(image_paths, class_lists):
            if stop_event.is_set():
                print("Received stop signal. Exiting worker.")
                break
            try:
                full_img_path = os.path.join(os.path.dirname(cfg.csv_file), img_path)
                if not os.path.exists(full_img_path):
                    print(f"Image not found: {full_img_path}")
                    continue
                with Image.open(full_img_path) as img:
                    img = img.convert("RGB")
                    w, h = img.size
                    saved = 0
                    coords = []
                    ROI_LEFT = cfg.roi_left
                    ROI_TOP = cfg.roi_top
                    ROI_RIGHT = cfg.roi_right
                    ROI_BOTTOM = cfg.roi_bottom
                    while saved < cfg.crops_per_image:
                        if ROI_RIGHT == 0:
                            ROI_RIGHT = w
                        if ROI_BOTTOM == 0:
                            ROI_BOTTOM = h    
                        left = random.randint(ROI_LEFT, max(ROI_LEFT, ROI_RIGHT - cfg.crop_width))
                        top = random.randint(ROI_TOP, max(ROI_TOP, ROI_BOTTOM - cfg.crop_height))
                        right = left + cfg.crop_width
                        bottom = top + cfg.crop_height
                        if right > w or bottom > h:
                            # skip
                            continue
                        crop = img.crop((left, top, right, bottom))
                        box = (left, top, right, bottom)
                        image_id = os.path.splitext(os.path.basename(img_path))[0]
                        if is_active_crop(crop, threshold=cfg.activity_threshold) and not is_overlapping(box, coords, prev_boxes=prev_coords_dict, image_id=image_id):
                            crop_tensor = to_tensor(crop)
                            path = f"{cfg.target_dir}/crop_{counter:06d}.pt"
                            if(cfg.savejpg):
                                pathjpg = f"{cfg.target_dir}/crop_{counter:06d}{class_list}.jpg"
                                crop.save(pathjpg)
                            torch.save(crop_tensor, path)
                            # build multi-hot vector
                            label_vec = [0.0] * len(label_to_idx)
                            for c in class_list:
                                if c in label_to_idx:
                                    label_vec[label_to_idx[c]] = 1.0
                            metadata.append([path] + label_vec)
                            coords.append(box)
                            counter += 1
                            saved += 1
                            coords_log.write(f"{path},{left},{top},{right},{bottom},{'|'.join(class_list)}\n")
                            # send small update: last crop path
                            queue.put(('text', f"Saved crop: {path}\n"))
                    # save overlay
                    if coords and cfg.analyze:
                        mask = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                        draw = ImageDraw.Draw(mask)
                        for (l, t, r, b) in coords:
                            draw.rectangle([l, t, r, b], fill=(0, 255, 0, 100))
                        composite = Image.alpha_composite(img.convert("RGBA"), mask)
                        composite = composite.convert("RGB")
                        overlay_path = os.path.join(cfg.target_dir, f"overlay_{os.path.splitext(os.path.basename(img_path))[0]}.jpg")
                        composite.save(overlay_path, optimize=True, quality=10)
                        # send image bytes for GUI preview
                        queue.put(('image', pil_to_bytes(composite, cfg.max_preview_size)))
                        queue.put(('text', f"Processed: {image_paths.index(img_path)}/{len(image_paths)}"))

            except Exception as e:
                queue.put(('text', f"Failed to process {img_path}: {e}\n"))

        coords_log.close()
        # save csv metadata
        with open(os.path.join(cfg.target_dir, "labels.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["path"] + unique_classes)
            writer.writerows(metadata)
        queue.put(('text', f"\n✅ Done! Saved {len(metadata)} crops in '{cfg.target_dir}'\n"))
        queue.put(('done', None))
    finally:
        sys.stdout = old_stdout


# Build GUI
def build_window(default_cfg: CropConfig):
    sg.theme('DarkBlue2')
    left_col = [
        [sg.Text('CSV file:'), sg.Input(default_cfg.csv_file, key='csv_file', size=(50,1)), sg.FileBrowse()],
        [sg.Text('Target dir:'), sg.Input(default_cfg.target_dir, key='target_dir', size=(50,1)), sg.FolderBrowse()],
        [sg.Text('Prev coords log:'), sg.Input(default_cfg.prev_coords_log_path, key='prev_coords_log_path', size=(50,1)), sg.FileBrowse()],
        [sg.Text('Crop size (w,h):'), sg.Input(str(default_cfg.crop_width), key='crop_width', size=(6,1)), sg.Input(str(default_cfg.crop_height), key='crop_height', size=(6,1))],
        [sg.Text('Crops per image:'), sg.Input(str(default_cfg.crops_per_image), key='crops_per_image', size=(6,1))],
        [sg.Checkbox('Save overlay for preview', default=default_cfg.analyze, key='analyze')],
        [sg.Checkbox('Save as jpg', default=default_cfg.savejpg, key='savejpg')],
        [sg.Text('Activity threshold:'), sg.Input(str(default_cfg.activity_threshold), key='activity_threshold', size=(6,1))],
        [sg.Text('ROI Left,Top,Right,Bottom:')],
        [sg.Input(str(default_cfg.roi_left), key='roi_left', size=(6,1)), sg.Input(str(default_cfg.roi_top), key='roi_top', size=(6,1)),
         sg.Input(str(default_cfg.roi_right), key='roi_right', size=(6,1)), sg.Input(str(default_cfg.roi_bottom), key='roi_bottom', size=(6,1))],
        [sg.Button('Run', key='run'), sg.Button('Stop', key='stop'), sg.Button('Reset', key='reset'), sg.Button('Exit')]
    ]

    right_col = [
        [sg.Text('Live Preview')],
        [sg.Image(key='preview', size=default_cfg.max_preview_size)],
        [sg.Text('_'*80)],
        [sg.Text('Console Output')],
        [sg.Multiline(size=(80,20), key='console', autoscroll=True, disabled=True)]
    ]

    layout = [[sg.Column(left_col), sg.VSeperator(), sg.Column(right_col)]]
    return sg.Window('Crop & Save - GUI', layout, finalize=True)


def main():
    default_cfg = CropConfig()
    window = build_window(default_cfg)
    q = Queue()
    worker_thread = None
    stop_event = threading.Event()

    while True:
        # drain queue first
        try:
            while not q.empty():
                typ, val = q.get_nowait()
                if typ == 'text':
                    window['console'].update(val, append=True)
                elif typ == 'image':
                    window['preview'].update(data=val)
                elif typ == 'done':
                    window['console'].update('\n=== WORKER FINISHED ===\n', append=True)
                    worker_thread = None
        except Exception:
            pass

        event, values = window.read(timeout=100)
        if event == sg.WIN_CLOSED or event == 'Exit':
            if worker_thread and worker_thread.is_alive():
                stop_event.set()
                worker_thread.join(timeout=2)
            break

        if event == 'reset':
            # reset inputs to defaults
            window['csv_file'].update(default_cfg.csv_file)
            window['target_dir'].update(default_cfg.target_dir)
            window['prev_coords_log_path'].update(default_cfg.prev_coords_log_path)
            window['crop_width'].update(default_cfg.crop_width)
            window['crop_height'].update(default_cfg.crop_height)
            window['crops_per_image'].update(default_cfg.crops_per_image)
            window['analyze'].update(default_cfg.analyze)
            window['savejpg'].update(default_cfg.savejpg)
            window['activity_threshold'].update(default_cfg.activity_threshold)
            window['roi_left'].update(default_cfg.roi_left)
            window['roi_top'].update(default_cfg.roi_top)
            window['roi_right'].update(default_cfg.roi_right)
            window['roi_bottom'].update(default_cfg.roi_bottom)

        if event == 'run':
            if worker_thread and worker_thread.is_alive():
                window['console'].update('A process is already running.\n', append=True)
                continue
            # build config from inputs
            cfg = CropConfig(
                csv_file=values['csv_file'],
                target_dir=values['target_dir'],
                prev_coords_log_path=values['prev_coords_log_path'],
                crop_width=int(values['crop_width']),
                crop_height=int(values['crop_height']),
                crops_per_image=int(values['crops_per_image']),
                analyze=bool(values['analyze']),
                savejpg=bool(values['savejpg']),
                activity_threshold=float(values['activity_threshold']),
                roi_left=int(values['roi_left']),
                roi_top=int(values['roi_top']),
                roi_right=int(values['roi_right']),
                roi_bottom=int(values['roi_bottom']),
            )
            stop_event.clear()
            worker_thread = threading.Thread(target=worker_run, args=(cfg, q, stop_event), daemon=True)
            worker_thread.start()
            window['console'].update('Started worker\n', append=True)

        if event == 'stop':
            if worker_thread and worker_thread.is_alive():
                stop_event.set()
                window['console'].update('Stop signal sent\n', append=True)

    window.close()


if __name__ == '__main__':
    main()
