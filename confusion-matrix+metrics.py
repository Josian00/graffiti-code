import torch
from sklearn.metrics import multilabel_confusion_matrix, ConfusionMatrixDisplay, classification_report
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

# --- Added imports for efficiency metrics ---
import os
import time
from torchinfo import summary
# ------------------------------------------

# --- Configuration ---
model_name = "swint"  # Change this to the desired model name
NUM_CLASSES = 4 # Adjust based on your dataset
model_state_dict_path = 'models_paper/swint_best_paper_test1_corrected.pth'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset_path = "F:/paper_crops_30_validation_corrected/labels.csv"
class_names = ['Dry-Toner', 'Liquid-Toner', 'Offset', 'Inkjet']
multilabel = True

# --- Added: Constants for Efficiency Metrics ---
# Adjust IMG_SIZE if your crops are not 224x224
IMG_SIZE = 224 
# Adjust BATCH_SIZE to match your DataLoader for a realistic throughput test
BATCH_SIZE = 8
# -----------------------------------------------


def measure_efficiency_metrics(model, device):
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
    dummy_input_shape = (BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE)
    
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
    if os.path.exists(model_state_dict_path):
        size_bytes = os.path.getsize(model_state_dict_path)
        size_mb = size_bytes / (1024 * 1024)
        print(f"Model Size (state_dict): {size_mb:.2f} MB")
    else:
        print(f"Could not find model path to measure size: {model_state_dict_path}")
        
    # --- 4. Latency (Inference Time) ---
    print("\n--- Measuring Latency & Throughput ---")
    dummy_input_latency = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(device)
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
    dummy_input_throughput = torch.randn(BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE).to(device)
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
        
    total_images = repetitions * BATCH_SIZE
    throughput_fps = total_images / total_time_s
    print(f"Throughput (Batch={BATCH_SIZE}): {throughput_fps:.2f} images/sec")
    print("="*30 + "\n")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_zoo = {
        "resnet50": lambda: _init_resnet50(),
        "resnet18": lambda: _init_resnet18(),
        "googlenet": lambda: _init_googlenet(),
        "mobilenet_v3": lambda: _init_mobilenet(),
        "squeezenet": lambda: _init_squeezenet(),
        "alexnet": lambda: _init_alexnet(),
        "convnext_tiny": lambda: _init_convnext(),
        "swin_v2_t": lambda: _init_swin(),
        "vit": lambda: _init_vit(),
        "deepten": lambda: _init_deepten(),
        "efficientnet": lambda: _init_efficientnet(),
        "swint": lambda: _init_swint()
    }

    try:
        model = model_zoo[model_name]()
    except Exception as e:
        print(f"Error initializing model {model_name}: {e}")
        return
    model.eval()

    # --- ADDED: Call to measure metrics ---
    # This is done *after* loading the model and *before* evaluation
    measure_efficiency_metrics(model, device)
    # --------------------------------------

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        # transforms.Resize((224, 224)), # Make sure your LazyDataset handles sizing or uncomment this
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    if multilabel:
        dataset = LazyMultiLabelCropDataset(csv_file=dataset_path, transform=transform_test)
    else:
        dataset = LazyCropDataset(csv_file=dataset_path, transform=transform_test)
    # Use BATCH_SIZE constant for the DataLoader
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=1, pin_memory=True)

    all_preds = []
    all_targets = []

    # Evaluation loop
    print("Starting model evaluation on dataset...")
    if multilabel:
        with torch.no_grad():
            for images, targets in tqdm(dataloader, total=len(dataloader), desc="Evaluating"):
                images = images.to(device)
                targets = targets.to(device).float()

                pred = model(images)
                probs = torch.sigmoid(pred)
                pred_labels = (probs > 0.5).int()

                all_preds.append(pred_labels.cpu().numpy())
                all_targets.append(targets.cpu().numpy())
    else:
        with torch.no_grad():
            for images, targets in tqdm(dataloader, total=len(dataloader), desc="Evaluating"):
                images = images.to(device)
                targets = targets.to(device).float() # Kept as float, but converted to long for one_hot

                pred = model(images)
                pred_labels = pred.argmax(1).int()

                pred_onehot = torch.nn.functional.one_hot(pred_labels, num_classes=NUM_CLASSES)
                all_preds.append(pred_onehot.cpu().numpy())

                targets_onehot = torch.nn.functional.one_hot(targets.long(), num_classes=NUM_CLASSES)
                all_targets.append(targets_onehot.cpu().numpy())


    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)


    conf_matrices = multilabel_confusion_matrix(all_targets, all_preds)

    # Optional: print or visualize per-label confusion
    for i, cm in enumerate(conf_matrices):
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["0", "1"])
        disp.plot(cmap="Blues")
        plt.title(f"Confusion Matrix for '{class_names[i]}'")
        plt.show()
        print(f"{class_names[i]}: TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}")
    
    print("\n" + "="*30)
    print("Classification Report")
    print("="*30)
    print(classification_report(all_targets, all_preds, target_names=class_names, zero_division=0, digits=4))


def _init_resnet50():
    model = resnet50()
    # model.load_state_dict(resnet50(weights="DEFAULT").state_dict()) # This line is redundant
    model = resnet50(weights="DEFAULT")
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_state_dict_path, map_location=device, weights_only=True))
    return model.to(device)

def _init_resnet18():
    model = resnet18(weights="DEFAULT")
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_state_dict_path, map_location=device, weights_only=True))
    return model.to(device)

def _init_googlenet():
    model = googlenet(weights="DEFAULT")
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_state_dict_path, map_location=device, weights_only=True))
    return model.to(device)

def _init_mobilenet():
    model = mobilenet_v3_large(weights="DEFAULT")
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_state_dict_path, map_location=device, weights_only=True))
    return model.to(device)

def _init_squeezenet():
    model = squeezenet1_1(weights="DEFAULT")
    model.classifier[1] = nn.Conv2d(512, NUM_CLASSES, kernel_size=1)
    model.load_state_dict(torch.load(model_state_dict_path, map_location=device, weights_only=True))
    model.num_classes = NUM_CLASSES
    return model.to(device)

def _init_alexnet():
    model = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_state_dict_path, map_location=device, weights_only=True))
    return model.to(device)

def _init_convnext():
    model = convnext.convnext_tiny(weights="DEFAULT")
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_state_dict_path, map_location=device, weights_only=True))
    return model.to(device)

def _init_swin():
    model = swin_v2_t(weights="DEFAULT")
    model.head = nn.Linear(model.head.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_state_dict_path, map_location=device, weights_only=True))
    return model.to(device)

def _init_vit():
    model = vision_transformer.vit_b_16(weights=vision_transformer.ViT_B_16_Weights.IMAGENET1K_V1).to(device)
    model.heads.head = nn.Linear(model.heads.head.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_state_dict_path, map_location=device, weights_only=True))
    return model.to(device)

def _init_deepten():
    model = DeepTEN(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(model_state_dict_path, map_location=device, weights_only=True))
    return model.to(device)

def _init_efficientnet():
    model = efficientnet.efficientnet_v2_s(weights="DEFAULT")
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_state_dict_path, map_location=device, weights_only=True))
    return model.to(device)

def _init_swint():
    model = swin_v2_t(weights='DEFAULT').to(device)
    model.head = nn.Linear(model.head.in_features, NUM_CLASSES)
    model = model.to(device)
    return model

if __name__ == "__main__":
    main()