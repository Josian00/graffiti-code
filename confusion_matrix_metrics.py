import torch
from sklearn.metrics import multilabel_confusion_matrix, ConfusionMatrixDisplay, classification_report
from sklearn.calibration import CalibrationDisplay
import matplotlib.pyplot as plt
import numpy as np
from torchvision.models import resnet18, resnet50, googlenet, mobilenet_v3_large, squeezenet1_1, alexnet, AlexNet_Weights, convnext, swin_v2_t, vision_transformer, efficientnet
from torch import nn
import torchvision.transforms as transforms
from torchvision.transforms import v2
# create_newdataset.py must be in the same directory
from create_newdataset import LazyMultiLabelCropDataset, LazyCropDataset
from torch.utils.data import DataLoader
from tqdm import tqdm
# deepten.py must be in the same directory
from deepten import DeepTEN
from init_models import model_zoo
from dataclasses import dataclass
from typing import List

# --- Added imports for efficiency metrics ---
import os
import time
from torchinfo import summary
# ------------------------------------------

#overload dataset class to return path of img
class CropDatasetWithPath(LazyMultiLabelCropDataset):
    def __getitem__(self, idx):
        image, target = super().__getitem__(idx)

        img_path = self.df.iloc[idx, 0]
        return image, target, img_path

# --- Backwards-compatible module-level defaults ---
model_name = "swint"  # Change this to the desired model name
NUM_CLASSES = 4 # Adjust based on your dataset
model_state_dict_path = 'models_paper/swint_best_paper+_100-30-30_final.pth'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset_path = "F:/mobile_x25_10_112/labels.csv"
class_names = ['Dry-Toner', 'Liquid-Toner', 'Offset', 'Inkjet']
multilabel = True

IMG_SIZE = 224
BATCH_SIZE = 8


@dataclass
class EvalConfig:
    model_name: str = 'swint'
    NUM_CLASSES: int = 4
    model_state_dict_path: str = 'models_paper/swint_best_paper+_100-30-30_final.pth'
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_path: str = 'F:/mobile_x25_10_112/labels.csv'
    class_names: List[str] = None
    multilabel: bool = True
    IMG_SIZE: int = 224
    BATCH_SIZE: int = 8
    show_plots: bool = True

    def __post_init__(self):
        if self.class_names is None:
            self.class_names = ['Dry-Toner', 'Liquid-Toner', 'Offset', 'Inkjet']


def measure_efficiency_metrics(model, device, cfg: EvalConfig):
    """
    Calculates and prints:
    1. Number of Parameters (from torchinfo)
    2. FLOPs / MACs (from torchinfo)
    3. Model Size on Disk (from .pth file)
    4. Latency (ms for batch_size=1)
    5. Throughput (images/sec for BATCH_SIZE)
    """
    print("\n" + "="*30)
    print("Measuring Efficiency Metrics...")
    print("="*30)

    # --- 1. Number of Parameters & 2. FLOPs (using torchinfo) ---
    # We use a dummy input matching the DataLoader batch size
    # (Batch, Channels, Height, Width)
    dummy_input_shape = (cfg.BATCH_SIZE, 3, cfg.IMG_SIZE, cfg.IMG_SIZE)
    
    # torchinfo provides Parameters, Model Size, and Mult-Adds (MACs)
    # Note: FLOPs ≈ 2 * MACs
    print(f"--- Model Summary (torchinfo) ---")
    print(f"Input shape: {dummy_input_shape}\n")
    try:
        stats = summary(model, 
                        input_size=dummy_input_shape,
                        verbose=0, # 0 = quiet, 1 = print summary
                        col_names=["kernel_size", "output_size", "num_params", "mult_adds"])
        print(stats) # Print the summary table
        
        # Extract key numbers
        total_params = stats.total_params / 1_000_000 # In Millions
        total_macs = stats.total_mult_adds / 1_000_000_000 # In Giga-MACs
        total_flops = (total_macs * 2) # In Giga-FLOPs
        
        print(f"\nTotal Parameters: {total_params:.2f} M")
        print(f"Total MACs: {total_macs:.2f} G")
        print(f"Total FLOPs (est.): {total_flops:.2f} G")

    except Exception as e:
        print(f"Could not get torchinfo summary. Error: {e}")
        print("Skipping Params/FLOPs calculation.")

    # --- 3. Model Size on Disk ---
    if os.path.exists(cfg.model_state_dict_path):
        size_bytes = os.path.getsize(cfg.model_state_dict_path)
        size_mb = size_bytes / (1024 * 1024)
        print(f"Model Size (state_dict): {size_mb:.2f} MB")
    else:
        print(f"Could not find model path to measure size: {cfg.model_state_dict_path}")
        
    # --- 4. Latency (Inference Time) ---
    print("\n--- Measuring Latency & Throughput ---")
    dummy_input_latency = torch.randn(1, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(device)
    repetitions = 100
    
    # Warm-up
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input_latency)
            
    if device.type == 'cuda':
        starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        timings = torch.zeros(repetitions)
        with torch.no_grad():
            for i in range(repetitions):
                starter.record()
                _ = model(dummy_input_latency)
                ender.record()
                torch.cuda.synchronize()
                timings[i] = starter.elapsed_time(ender) # milliseconds
        mean_latency_ms = timings.mean().item()
        std_latency_ms = timings.std().item()
        print(f"GPU Latency (Batch=1): {mean_latency_ms:.2f} ± {std_latency_ms:.2f} ms")
    else: # CPU Fallback
        start_time = time.perf_counter()
        with torch.no_grad():
            for _ in range(repetitions):
                _ = model(dummy_input_latency)
        end_time = time.perf_counter()
        mean_latency_ms = ((end_time - start_time) / repetitions) * 1000
        print(f"CPU Latency (Batch=1): {mean_latency_ms:.2f} ms")
        
    # --- 5. Throughput ---
    dummy_input_throughput = torch.randn(cfg.BATCH_SIZE, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(device)
    total_time_s = 0
    
    # Warm-up
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input_throughput)
            
    if device.type == 'cuda':
        starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.no_grad():
            for i in range(repetitions):
                starter.record()
                _ = model(dummy_input_throughput)
                ender.record()
                torch.cuda.synchronize()
                total_time_s += starter.elapsed_time(ender) / 1000.0 # seconds
    else: # CPU Fallback
        start_time = time.perf_counter()
        with torch.no_grad():
            for _ in range(repetitions):
                _ = model(dummy_input_throughput)
        end_time = time.perf_counter()
        total_time_s = end_time - start_time # Already in seconds
        
    total_images = repetitions * cfg.BATCH_SIZE
    throughput_fps = total_images / total_time_s
    print(f"Throughput (Batch={cfg.BATCH_SIZE}): {throughput_fps:.2f} images/sec")
    print("="*30 + "\n")


def main(cfg: EvalConfig = EvalConfig()):
    print("Evaluating ...")
    device = cfg.device

    try:
        model = model_zoo[cfg.model_name](device, cfg.NUM_CLASSES)
        model.load_state_dict(torch.load(cfg.model_state_dict_path, weights_only=True))
    except Exception as e:
        print(f"Error initializing model {cfg.model_name}: {e}")
        return
    model.eval()

    # Measure efficiency using cfg
    measure_efficiency_metrics(model, device, cfg)

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
        #,transforms.Resize((224,224), transforms.InterpolationMode.BICUBIC, antialias=True)
    ])

    if cfg.multilabel:
        dataset = CropDatasetWithPath(csv_file=cfg.dataset_path, transform=transform_test)
    else:
        dataset = LazyCropDataset(csv_file=cfg.dataset_path, transform=transform_test)
    # Use cfg.BATCH_SIZE for the DataLoader
    dataloader = DataLoader(dataset, batch_size=cfg.BATCH_SIZE, num_workers=1, pin_memory=True)

    all_preds = []
    all_targets = []
    all_probs = []

    # Evaluation loop
    print("Starting model evaluation on dataset...")
    if cfg.multilabel:
        with open('crop_predictions.txt', "w") as f:
            with torch.no_grad():
                for images, targets, img_paths in tqdm(dataloader, total=len(dataloader), desc="Evaluating", mininterval=50, maxinterval=100):
                    images = images.to(device)
                    targets = targets.to(device).float()

                    pred = model(images)
                    probs = torch.sigmoid(pred)
                    pred_labels = (probs > 0.5).int()
                    
                    all_probs.append(probs.cpu().numpy())
                    all_preds.append(pred_labels.cpu().numpy())
                    all_targets.append(targets.cpu().numpy())

                    for i in range(len(img_paths)):
                        is_correct = np.array_equal(pred_labels.cpu().numpy()[i], targets.cpu().numpy()[i])
                        f.write(f"{img_paths[i]}: correct, Targets:{list(targets.cpu().numpy()[i])}, Predictions:{list(pred_labels.cpu().numpy()[i])}\n" if is_correct else f"{img_paths[i]}: incorrect, Targets:{list(targets.cpu().numpy()[i])}, Predictions:{list(pred_labels.cpu().numpy()[i])}\n")
    else:
        with torch.no_grad():
            for images, targets in tqdm(dataloader, total=len(dataloader), desc="Evaluating", mininterval=50, maxinterval=100):
                images = images.to(device)
                targets = targets.to(device).float() # Kept as float, but converted to long for one_hot

                pred = model(images)
                pred_labels = pred.argmax(1).int()
                probs = torch.nn.functional.softmax(pred, dim=1)

                pred_onehot = torch.nn.functional.one_hot(pred_labels, num_classes=cfg.NUM_CLASSES)
                all_preds.append(pred_onehot.cpu().numpy())

                targets_onehot = torch.nn.functional.one_hot(targets.long(), num_classes=cfg.NUM_CLASSES)
                all_targets.append(targets_onehot.cpu().numpy())

                prob_onehot = torch.nn.functional.one_hot(probs.long(), num_classes=cfg.NUM_CLASSES)
                all_probs.append(prob_onehot.onehot.cpu().numpy())


    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)
    all_probs = np.vstack(all_probs)

    conf_matrices = multilabel_confusion_matrix(all_targets, all_preds)

    # Optional: print or visualize per-label confusion
    for i, cm in enumerate(conf_matrices):
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["0", "1"])
        disp.plot(cmap="Blues")
        plt.title(f"Confusion Matrix for '{cfg.class_names[i]}'")
        if cfg.show_plots:
            plt.show()
        else:
            plt.close()
        print(f"{cfg.class_names[i]}: TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}")
    

    for i in range(NUM_CLASSES):
        disp = CalibrationDisplay.from_predictions(all_targets[:, i], all_probs[:, i])
        plt.title(f"Visual reliability Plot for {cfg.class_names[i]}")
        if cfg.show_plots:
            plt.show()
        else:
            plt.close()
    
    print("\n" + "="*30)
    print("Classification Report")
    print("="*30)
    print(classification_report(all_targets, all_preds, target_names=cfg.class_names, zero_division=0, digits=4))

if __name__ == "__main__":
    main()