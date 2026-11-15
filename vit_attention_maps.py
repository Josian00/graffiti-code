import os
import math
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import swin_v2_t
from tqdm import tqdm
from torch import nn
import numpy as np
import cv2

# --- Configuration ---
LARGE_IMAGE_PATH = "F:\PaperDataset+\Offset-Elektrophoto_01.tif"  # <-- Set your large image path
OUTPUT_DIR = "sliding_vit_map2"               # <-- Output directory
MODEL_STATE_DICT_PATH = "models_paper/swint_best_paper+_100-30-30_final.pth" # <-- Your weights
NUM_CLASSES = 4 

# Large Window Configuration
WINDOW_SIZE = 560   # Increased from 224
STEP_SIZE = 280     # 50% overlap for smooth blending
PATCH_SIZE = 16      # Standard for ViT-B/16
CLASS_NAMES = ['Dry-Toner', 'Liquid-Toner', 'Offset', 'Inkjet']

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _init_swint_large_window():
    """Initializes Swin-T and loads custom weights."""
    model = swin_v2_t(weights="DEFAULT")
    model.head = nn.Linear(model.head.in_features, NUM_CLASSES)
    
    try:
        model.load_state_dict(torch.load(MODEL_STATE_DICT_PATH, map_location=device, weights_only=True))
    except Exception as e:
        print(f"Warning: Model weights could not be loaded. Error: {e}")
    
    return model.to(device)

def process_large_image_swint():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Initializing Swin-T for {WINDOW_SIZE}x{WINDOW_SIZE} inference...")
    model = _init_swint_large_window()
    model.eval()

    # Standard preprocessing
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Load Large Image
    original_large_img = cv2.imread(LARGE_IMAGE_PATH)
    if original_large_img is None:
        print(f"Error: Could not load image at {LARGE_IMAGE_PATH}")
        return
    
    original_large_img = cv2.cvtColor(original_large_img, cv2.COLOR_BGR2RGB)
    H, W, _ = original_large_img.shape

    # Pad image boundaries so we don't drop edge pixels during sliding window
    pad_h = max(0, WINDOW_SIZE - H % WINDOW_SIZE) if H % WINDOW_SIZE != 0 else 0
    pad_w = max(0, WINDOW_SIZE - W % WINDOW_SIZE) if W % WINDOW_SIZE != 0 else 0
    if pad_h > 0 or pad_w > 0:
        original_large_img = cv2.copyMakeBorder(original_large_img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        H, W, _ = original_large_img.shape

    # Setup accumulation matrices for heatmaps and overlap counts
    heatmaps = {i: np.zeros((H, W), dtype=np.float32) for i in range(NUM_CLASSES)}
    counts = np.zeros((H, W), dtype=np.float32)

    # Hooks for Grad-CAM
    gradients, activations = [], []

    def save_gradient(module, grad_input, grad_output):
        gradients.append(grad_output[0].detach() if isinstance(grad_output, tuple) else grad_output.detach())

    def save_activation(module, input, output):
        activations.append(output[0].detach() if isinstance(output, tuple) else output.detach())

    # Target the last layer normalization in the Swin features block
    target_layer = model.features[-1][-1].norm1
    target_layer.register_forward_hook(save_activation)
    target_layer.register_full_backward_hook(save_gradient)

    # Calculate sliding window steps
    y_steps = list(range(0, H - WINDOW_SIZE + 1, STEP_SIZE))
    if not y_steps or y_steps[-1] != H - WINDOW_SIZE: y_steps.append(H - WINDOW_SIZE)
        
    x_steps = list(range(0, W - WINDOW_SIZE + 1, STEP_SIZE))
    if not x_steps or x_steps[-1] != W - WINDOW_SIZE: x_steps.append(W - WINDOW_SIZE)

    print(f"Processing image of size {W}x{H} with {len(y_steps) * len(x_steps)} large patches...")

    # Main Sliding Window Loop
    for y in tqdm(y_steps, desc="Y-Axis Progress"):
        for x in x_steps:
            patch = original_large_img[y:y+WINDOW_SIZE, x:x+WINDOW_SIZE]
            input_tensor = transform(patch).unsqueeze(0).requires_grad_().to(device)

            # Clear activations ONCE before the forward pass
            activations.clear()
            output = model(input_tensor)

            if not activations:
                continue
            
            # Save the activation matrix so it isn't lost during the multi-class loop
            current_act = activations[0].clone()

            for class_idx in range(NUM_CLASSES):
                # Clear gradients for the backward pass
                gradients.clear()
                model.zero_grad()

                loss = output[0, class_idx]
                loss.backward(retain_graph=True) 

                if not gradients:
                    continue

                grad = gradients[0]
                act = current_act 

                # Torchvision Swin outputs [Batch, Height, Width, Channels]
                # We permute to [Batch, Channels, Height, Width] for standard Grad-CAM math
                grad = grad.permute(0, 3, 1, 2)
                act = act.permute(0, 3, 1, 2)

                # Standard Grad-CAM calculation
                weights = torch.mean(grad, dim=(2, 3), keepdim=True)
                gradcam_map = torch.sum(weights * act, dim=1).squeeze()
                gradcam_map = F.relu(gradcam_map).detach().cpu().numpy()
                
                # Normalize patch map 
                if gradcam_map.max() != 0:
                    gradcam_map = gradcam_map / gradcam_map.max()
                
                # Resize from feature grid (e.g., 35x35) back up to WINDOW_SIZE (1120x1120)
                gradcam_map_resized = cv2.resize(gradcam_map, (WINDOW_SIZE, WINDOW_SIZE))

                # Accumulate data
                heatmaps[class_idx][y:y+WINDOW_SIZE, x:x+WINDOW_SIZE] += gradcam_map_resized
            
            # Record overlap count to average the heatmaps properly
            counts[y:y+WINDOW_SIZE, x:x+WINDOW_SIZE] += 1

    print("\nProcessing complete. Generating and saving full-resolution overlay images...")

    original_img_norm = original_large_img.astype(np.float32) / 255.0

    # Save outputs
    for class_idx in range(NUM_CLASSES):
        # Average out the overlapping regions
        avg_heatmap = heatmaps[class_idx] / (counts + 1e-8)
        
        # Global Normalization for the assembled map
        if avg_heatmap.max() > 0:
            avg_heatmap = (avg_heatmap - avg_heatmap.min()) / (avg_heatmap.max() - avg_heatmap.min())
            
        # Create Jet Colormap
        heatmap_color = cv2.applyColorMap(np.uint8(255 * avg_heatmap), cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Overlay map over original image (40% Heatmap / 60% Image)
        overlay = (0.4 * heatmap_color) + (0.6 * original_img_norm)
        overlay = np.clip(overlay, 0, 1)

        # Convert to BGR for OpenCV saving
        overlay_bgr = cv2.cvtColor(np.uint8(255 * overlay), cv2.COLOR_RGB2BGR)

        class_name = CLASS_NAMES[class_idx]
        output_filename = os.path.join(OUTPUT_DIR, f"swint_gradcam_{class_name}_full.jpg")
        cv2.imwrite(output_filename, overlay_bgr)
        print(f"Saved: {output_filename}")

if __name__ == "__main__":
    process_large_image_swint()