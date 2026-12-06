import os
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import resnet50, resnet18, googlenet, mobilenet_v3_large, squeezenet1_1, alexnet, convnext, swin_v2_t, vision_transformer, AlexNet_Weights, efficientnet
from PIL import Image
from tqdm import tqdm
from torch import nn
import numpy as np
import cv2
import timm


try:
    from deepten import DeepTEN
except ImportError:
    print("DeepTEN module not found. It will be unavailable.")

#Config
LARGE_IMAGE_PATH = "F:\PaperDataset+\Offset-Elektrophoto_01.tif" 
OUTPUT_DIR = "sliding_map_2048"                  
MODEL_STATE_DICT_PATH = "models_paper/convnext_tiny_best_paper+_100-30-30_final.pth"
NUM_CLASSES = 4 
MODEL_NAME = "convnext_tiny"

WINDOW_SIZE = 2048
STEP_SIZE = 1024
CLASS_NAMES = ['Dry-Toner', 'Liquid-Toner', 'Offset', 'Inkjet']

Image.MAX_IMAGE_PIXELS = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _init_resnet50():
    model = resnet50()
    model.load_state_dict(resnet50(weights="DEFAULT").state_dict())
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_STATE_DICT_PATH, map_location=device, weights_only=True))
    return model.to(device)

def _init_resnet18():
    model = resnet18()
    model.load_state_dict(resnet18(weights="DEFAULT").state_dict())
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_STATE_DICT_PATH, map_location=device, weights_only=True))
    return model.to(device)

def _init_googlenet():
    model = googlenet(weights="DEFAULT")
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_STATE_DICT_PATH, map_location=device, weights_only=True))
    return model.to(device)

def _init_mobilenet():
    model = mobilenet_v3_large(weights="DEFAULT")
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_STATE_DICT_PATH, map_location=device, weights_only=True))
    return model.to(device)

def _init_squeezenet():
    model = squeezenet1_1(weights="DEFAULT")
    model.classifier[1] = nn.Conv2d(512, NUM_CLASSES, kernel_size=1)
    model.load_state_dict(torch.load(MODEL_STATE_DICT_PATH, map_location=device, weights_only=True))
    model.num_classes = NUM_CLASSES
    return model.to(device)

def _init_alexnet():
    model = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_STATE_DICT_PATH, map_location=device, weights_only=True))
    return model.to(device)

def _init_convnext():
    model = convnext.convnext_tiny(weights="DEFAULT")
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_STATE_DICT_PATH, map_location=device, weights_only=True))
    return model.to(device)

def _init_vit():
    model = vision_transformer.vit_b_16(weights=vision_transformer.ViT_B_16_Weights.IMAGENET1K_V1).to(device)
    model.heads.head = nn.Linear(model.heads.head.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_STATE_DICT_PATH, map_location=device, weights_only=True))
    return model.to(device)

def _init_deepten():
    model = DeepTEN(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(MODEL_STATE_DICT_PATH, map_location=device, weights_only=True))
    return model.to(device)

def _init_efficientnet():
    model = efficientnet.efficientnet_v2_s(weights="DEFAULT")
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_STATE_DICT_PATH, map_location=device, weights_only=True))
    return model.to(device)

def _init_swint():
    model = swin_v2_t(weights="DEFAULT")
    model.head = nn.Linear(model.head.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_STATE_DICT_PATH, map_location=device, weights_only=True))
    return model.to(device)

def _init_deit():
    model = timm.create_model('deit_tiny_patch16_224', pretrained=True)
    model.head = nn.Linear(model.head.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_STATE_DICT_PATH, map_location=device, weights_only=True))
    return model.to(device)

def _init_dino():
    model = timm.create_model('vit_small_plus_patch16_dinov3_qkvb.lvd1689m', pretrained=True)
    model.reset_classifier(num_classes=NUM_CLASSES, global_pool='token')
    return model.to(device)

# Grad-CAM Helpers
def transformer_reshape_transform(tensor, model_name):
    if len(tensor.shape) == 4:
        return tensor.permute(0, 3, 1, 2)
    if len(tensor.shape) == 3:
        b, n, c = tensor.shape
        if "deit" in model_name or "vit" in model_name:
            grid_size = int(np.sqrt(n - 1)) 
            result = tensor[:, 1:, :].reshape(b, grid_size, grid_size, c)
            return result.permute(0, 3, 1, 2)
        else:
            grid_size = int(np.sqrt(n))
            result = tensor.reshape(b, grid_size, grid_size, c)
            return result.permute(0, 3, 1, 2)
    return tensor

def get_target_layer(model, model_name):
    if model_name in ["resnet50", "resnet18"]: return model.layer4[-1]
    elif model_name == "googlenet": return model.inception5b
    elif model_name == "mobilenet_v3": return model.features[-1] 
    elif model_name == "squeezenet": return model.features[-1]
    elif model_name == "alexnet": return model.features[-1]
    elif model_name == "convnext_tiny": return model.features[-1][-1] 
    elif model_name == "vit": return model.encoder.layers[-1].norm2
    elif model_name == "efficientnet": return model.features[-1]
    elif model_name == "swint": return model.features[-1][-1].norm1
    elif model_name == "deit": return model.blocks[-1].norm2
    elif model_name == "deepten":
        last_conv_module = None
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d): last_conv_module = module
        if last_conv_module is not None: return last_conv_module
        else: raise ValueError("Could not auto-determine target layer for DeepTEN.")
    else: raise ValueError(f"Unknown model_name: {model_name}")


def process_large_image():
    # Setup Output
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Initialize Model
    model_zoo = {
        "resnet50": _init_resnet50, "resnet18": _init_resnet18, "googlenet": _init_googlenet,
        "mobilenet_v3": _init_mobilenet, "squeezenet": _init_squeezenet, "alexnet": _init_alexnet,
        "convnext_tiny": _init_convnext, "vit": _init_vit, "deepten": _init_deepten,
        "efficientnet": _init_efficientnet, "swint": _init_swint, "deit": _init_deit, "dino": _init_dino,
    }

    try:
        model = model_zoo[MODEL_NAME]()
    except Exception as e:
        print(f"Error initializing model {MODEL_NAME}: {e}")
        return

    model.eval()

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

    # Pad image if smaller than WINDOW_SIZE
    if H < WINDOW_SIZE or W < WINDOW_SIZE:
        pad_h = max(0, WINDOW_SIZE - H)
        pad_w = max(0, WINDOW_SIZE - W)
        original_large_img = cv2.copyMakeBorder(original_large_img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        H, W, _ = original_large_img.shape

    heatmaps = {i: np.zeros((H, W), dtype=np.float32) for i in range(NUM_CLASSES)}
    counts = np.zeros((H, W), dtype=np.float32)

    gradients, activations = [], []

    def save_gradient(module, grad_input, grad_output):
        gradients.append(grad_output[0].detach() if isinstance(grad_output, tuple) else grad_output.detach())

    def save_activation(module, input, output):
        activations.append(output[0].detach() if isinstance(output, tuple) else output.detach())

    target_layer = get_target_layer(model, MODEL_NAME)
    target_layer.register_forward_hook(save_activation)
    target_layer.register_full_backward_hook(save_gradient)

    y_steps = list(range(0, H - WINDOW_SIZE + 1, STEP_SIZE))
    if y_steps[-1] != H - WINDOW_SIZE: y_steps.append(H - WINDOW_SIZE)
        
    x_steps = list(range(0, W - WINDOW_SIZE + 1, STEP_SIZE))
    if x_steps[-1] != W - WINDOW_SIZE: x_steps.append(W - WINDOW_SIZE)

    print(f"Processing image of size {W}x{H} with {len(y_steps) * len(x_steps)} patches...")

    for y in tqdm(y_steps, desc="Y-Axis Progress"):
        for x in x_steps:
            patch = original_large_img[y:y+WINDOW_SIZE, x:x+WINDOW_SIZE]
            input_tensor = transform(patch).unsqueeze(0).requires_grad_().to(device)

            # CLEAR activations ONCE before the forward pass
            activations.clear()
            output = model(input_tensor)

            if not activations:
                continue
            
            # Save the activation so it isn't lost during the class loop
            current_act = activations[0].clone()

            for class_idx in range(NUM_CLASSES):
                # ONLY clear gradients for the backward pass
                gradients.clear()
                model.zero_grad()

                loss = output[0, class_idx]
                loss.backward(retain_graph=True) 

                if not gradients:
                    continue

                grad = gradients[0]
                act = current_act # Use the saved activation

                if "deit" in MODEL_NAME or "swin" in MODEL_NAME:
                    grad = transformer_reshape_transform(grad, MODEL_NAME)
                    act = transformer_reshape_transform(act, MODEL_NAME)

                weights = torch.mean(grad, dim=(2, 3), keepdim=True)
                gradcam_map = torch.sum(weights * act, dim=1).squeeze()
                gradcam_map = F.relu(gradcam_map).detach().cpu().numpy()
                
                # Standard normalization (0 to 1)
                if gradcam_map.max() != 0:
                    gradcam_map = gradcam_map / gradcam_map.max()
                
                gradcam_map_resized = cv2.resize(gradcam_map, (WINDOW_SIZE, WINDOW_SIZE))

                heatmaps[class_idx][y:y+WINDOW_SIZE, x:x+WINDOW_SIZE] += gradcam_map_resized
            
            counts[y:y+WINDOW_SIZE, x:x+WINDOW_SIZE] += 1

    print("\nProcessing complete. Generating and saving full-resolution overlay images...")

    original_img_norm = original_large_img.astype(np.float32) / 255.0

    for class_idx in range(NUM_CLASSES):
        avg_heatmap = heatmaps[class_idx] / (counts + 1e-8)
        
        if avg_heatmap.max() > 0:
            avg_heatmap = (avg_heatmap - avg_heatmap.min()) / (avg_heatmap.max() - avg_heatmap.min())
            
        heatmap_color = cv2.applyColorMap(np.uint8(255 * avg_heatmap), cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        overlay = (0.4 * heatmap_color) + (0.6 * original_img_norm)
        overlay = np.clip(overlay, 0, 1)

        overlay_bgr = cv2.cvtColor(np.uint8(255 * overlay), cv2.COLOR_RGB2BGR)

        class_name = CLASS_NAMES[class_idx]
        output_filename = os.path.join(OUTPUT_DIR, f"gradcam_{class_name}_full_overlay.jpg")
        cv2.imwrite(output_filename, overlay_bgr)
        print(f"Saved: {output_filename}")
    # Setup Output
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Initialize Model
    model_zoo = {
        "resnet50": _init_resnet50, "resnet18": _init_resnet18, "googlenet": _init_googlenet,
        "mobilenet_v3": _init_mobilenet, "squeezenet": _init_squeezenet, "alexnet": _init_alexnet,
        "convnext_tiny": _init_convnext, "vit": _init_vit, "deepten": _init_deepten,
        "efficientnet": _init_efficientnet, "swint": _init_swint, "deit": _init_deit, "dino": _init_dino,
    }

    try:
        model = model_zoo[MODEL_NAME]()
    except Exception as e:
        print(f"Error initializing model {MODEL_NAME}: {e}")
        return

    model.eval()

    # We remove CenterCrop because we manually extract patches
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

    # Pad image if smaller than WINDOW_SIZE
    if H < WINDOW_SIZE or W < WINDOW_SIZE:
        pad_h = max(0, WINDOW_SIZE - H)
        pad_w = max(0, WINDOW_SIZE - W)
        original_large_img = cv2.copyMakeBorder(original_large_img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        H, W, _ = original_large_img.shape

    # Setup accumulation matrices for heatmaps and overlap counts
    heatmaps = {i: np.zeros((H, W), dtype=np.float32) for i in range(NUM_CLASSES)}
    counts = np.zeros((H, W), dtype=np.float32)

    # Setup Grad-CAM hooks
    gradients, activations = [], []

    def save_gradient(module, grad_input, grad_output):
        gradients.append(grad_output[0].detach() if isinstance(grad_output, tuple) else grad_output.detach())

    def save_activation(module, input, output):
        activations.append(output[0].detach() if isinstance(output, tuple) else output.detach())

    target_layer = get_target_layer(model, MODEL_NAME)
    target_layer.register_forward_hook(save_activation)
    target_layer.register_full_backward_hook(save_gradient)

    # Compute valid top-left coordinates for patches
    y_steps = list(range(0, H - WINDOW_SIZE + 1, STEP_SIZE))
    if y_steps[-1] != H - WINDOW_SIZE: y_steps.append(H - WINDOW_SIZE)
        
    x_steps = list(range(0, W - WINDOW_SIZE + 1, STEP_SIZE))
    if x_steps[-1] != W - WINDOW_SIZE: x_steps.append(W - WINDOW_SIZE)

    print(f"Processing image of size {W}x{H} with {len(y_steps) * len(x_steps)} patches...")

    # Sliding Window Loop
    for y in tqdm(y_steps, desc="Y-Axis Progress"):
        for x in x_steps:
            # Extract patch
            patch = original_large_img[y:y+WINDOW_SIZE, x:x+WINDOW_SIZE]
            
            # Preprocess
            input_tensor = transform(patch).unsqueeze(0).requires_grad_().to(device)

            # Forward pass
            output = model(input_tensor)

            # Process every class for this specific patch
            for class_idx in range(NUM_CLASSES):
                gradients.clear()
                activations.clear()
                model.zero_grad()

                # Backward pass
                loss = output[0, class_idx]
                loss.backward(retain_graph=True) # Retain graph because we backward multiple times

                if not gradients or not activations:
                    continue

                grad = gradients[0]
                act = activations[0]

                if "deit" in MODEL_NAME or "swin" in MODEL_NAME:
                    grad = transformer_reshape_transform(grad, MODEL_NAME)
                    act = transformer_reshape_transform(act, MODEL_NAME)

                # Grad-CAM calculation for patch
                weights = torch.mean(grad, dim=(2, 3), keepdim=True)
                gradcam_map = torch.sum(weights * act, dim=1).squeeze()
                gradcam_map = F.relu(gradcam_map).detach().cpu().numpy()
                
                # Normalize patch Grad-CAM
                if gradcam_map.max() != 0:
                    gradcam_map = gradcam_map / gradcam_map.max()
                
                gradcam_map_resized = cv2.resize(gradcam_map, (WINDOW_SIZE, WINDOW_SIZE))

                # Add to full heatmap
                heatmaps[class_idx][y:y+WINDOW_SIZE, x:x+WINDOW_SIZE] += gradcam_map_resized
            
            # Record that this region was processed (to average overlaps later)
            counts[y:y+WINDOW_SIZE, x:x+WINDOW_SIZE] += 1

    print("\nProcessing complete. Generating and saving full-resolution overlay images...")

    # Post-process and save
    original_img_norm = original_large_img.astype(np.float32) / 255.0

    for class_idx in range(NUM_CLASSES):
        # Average the overlaps
        avg_heatmap = heatmaps[class_idx] / (counts + 1e-8)
        
        # Global normalization for the assembled map
        if avg_heatmap.max() > 0:
            avg_heatmap = (avg_heatmap - avg_heatmap.min()) / (avg_heatmap.max() - avg_heatmap.min())
            
        # Apply Colormap
        heatmap_color = cv2.applyColorMap(np.uint8(255 * avg_heatmap), cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Overlay
        overlay = (0.4 * heatmap_color) + (0.6 * original_img_norm)
        overlay = np.clip(overlay, 0, 1)

        # Convert back to standard 8-bit BGR for OpenCV saving
        overlay_bgr = cv2.cvtColor(np.uint8(255 * overlay), cv2.COLOR_RGB2BGR)

        # Save
        class_name = CLASS_NAMES[class_idx]
        output_filename = os.path.join(OUTPUT_DIR, f"gradcam_{class_name}_full_overlay.jpg")
        cv2.imwrite(output_filename, overlay_bgr)
        print(f"Saved: {output_filename}")


if __name__ == "__main__":
    process_large_image()