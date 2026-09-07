import random
import torch
import torch.nn.functional as F
from torchvision import  transforms
from torchvision.models import resnet50, resnet18, googlenet, mobilenet_v3_large, squeezenet1_1, alexnet, convnext, swin_v2_t, vision_transformer, AlexNet_Weights, efficientnet
from PIL import Image
from tqdm import tqdm
from torch import nn
from deepten import DeepTEN
from create_newdataset import LazyCropDataset, LazyMultiLabelCropDataset
import matplotlib.pyplot as plt
import numpy as np
import cv2
import timm

# Setup
multilabel = True
dataset_path = "F:\paper+_crops_50_validation_final\labels.csv"
model_state_dict_path = "models_paper/swint_best_paper+_100-30-30_final.pth"
NUM_CLASSES = 4  # Adjust based on your dataset
model_name = "swint"  # Change this to the desired model name
Image.MAX_IMAGE_PIXELS = None
img_index = 627#557#116 #8459#5859#5856#5800#21000#11000#3000#186
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    if multilabel:
        dataset = LazyMultiLabelCropDataset(csv_file=dataset_path)
    else:
        dataset = LazyCropDataset(csv_file=dataset_path)

    model_zoo = {
        "resnet50": lambda: _init_resnet50(),
        "resnet18": lambda: _init_resnet18(),
        "googlenet": lambda: _init_googlenet(),
        "mobilenet_v3": lambda: _init_mobilenet(),
        "squeezenet": lambda: _init_squeezenet(),
        "alexnet": lambda: _init_alexnet(),
        "convnext_tiny": lambda: _init_convnext(),
        "vit": lambda: _init_vit(),
        "deepten": lambda: _init_deepten(),
        "efficientnet": lambda: _init_efficientnet(),
        "swint": lambda: _init_swint(),
        "deit": lambda: _init_deit(),
        "dino": lambda: _init_dino(),
    }

    try:
        model = model_zoo[model_name]()
    except Exception as e:
        print(f"Error initializing model {model_name}: {e}")

    model.eval()

    transform = transforms.Compose([
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


    # Load image and label
    img, label = dataset.__getitem__(img_index)
    input_tensor = transform(img).unsqueeze(0).requires_grad_()
    input_tensor = input_tensor.to(device)

    logits = model(input_tensor)
    if multilabel:
        pred_probab = torch.sigmoid(logits)
        pred_labels = (pred_probab > 0.5).int()
    else:
        pred_labels = torch.argmax(logits, dim=1).int()
        pred_labels = logits.argmax(1)
        pred_onehot = torch.nn.functional.one_hot(pred_labels, num_classes=NUM_CLASSES)
    print(f"Predicted labels: {pred_labels}, Actual labels: {label}")

    # Denormalize image for visualization
    original_img = transform(img).permute(1, 2, 0).numpy()
    original_img = original_img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    original_img = np.clip(original_img, 0, 1)

    #Grad-CAM
    gradients = []
    activations = []

    def save_gradient(module, grad_input, grad_output):
        # Ensure we are getting the actual tensor
        if isinstance(grad_output, tuple):
            gradients.append(grad_output[0].detach())
        else:
            gradients.append(grad_output.detach())

    def save_activation(module, input, output):
        if isinstance(output, tuple):
            activations.append(output[0].detach())
        else:
            activations.append(output.detach())

    # Find the target layer automatically based on model_name
    try:
        target_layer = get_target_layer(model, model_name)
    except Exception as e:
        print(f"Error getting target layer for {model_name}: {e}")
        print("Stopping visualization.")
        return # Exit main if we can't get the layer

    target_layer.register_forward_hook(save_activation)
    target_layer.register_full_backward_hook(save_gradient)

    active_classes = torch.nonzero(label, as_tuple=False).flatten().tolist()
    #active_classes = [0, 1, 2, 3, 4, 5, 6]  # Uncomment to visualize all classes
    #active_classes = torch.nonzero(pred_labels, as_tuple=False).flatten().tolist()


    for class_idx in active_classes:
        print(f"\nVisualizing for class {class_idx}...")

        # Clear previous gradients
        gradients.clear()
        activations.clear()
        model.zero_grad()

        # Forward pass
        output = model(input_tensor)
        logit = output[0, class_idx].item()
        prob = torch.sigmoid(output[0, class_idx]).item()

        # Backward pass
        loss = output[0, class_idx]
        loss.backward()

        grad = gradients[0]
        act = activations[0]

        # Apply reshape if it's a transformer
        if "deit" in model_name or "swin" in model_name:
            grad = transformer_reshape_transform(grad, model_name)
            act = transformer_reshape_transform(act, model_name)

        # Standard Grad-CAM calculation:
        # 1. Global Average Pool the gradients to get 'importance weights'
        weights = torch.mean(grad, dim=(2, 3), keepdim=True)
        # 2. Weighted sum of activations
        gradcam_map = torch.sum(weights * act, dim=1).squeeze()
        
        # 3. ReLU and Normalize
        gradcam_map = F.relu(gradcam_map).detach().cpu().numpy()
        gradcam_map = 1.0 - (gradcam_map / (gradcam_map.max() + 1e-8))
        gradcam_map_resized = cv2.resize(gradcam_map, (224, 224))
        gradcam_colormap = cv2.applyColorMap(np.uint8(255 * gradcam_map_resized), cv2.COLORMAP_JET)
        gradcam_colormap = cv2.cvtColor(gradcam_colormap, cv2.COLOR_BGR2RGB)
        overlay = (0.4 * gradcam_colormap / 255.0 + 0.6 * original_img)

        # Grad-CAM gradient
        gradcam_strength = grad.abs().mean().item()

        # Plot
        class_names = ['Dry-Toner', 'Liquid-Toner', 'Offset', 'Inkjet']
        fig, axs = plt.subplots(1, 2, figsize=(15, 5))
        fig.suptitle(
        f"Class {class_names[class_idx]} | Confidence: {prob:.3f} | "
        f"Grad-CAM Gradient: {gradcam_strength:.4f} | ",
        fontsize=14
        )

        axs[0].imshow(original_img)
        axs[0].axis('off')
        axs[0].set_title("Original Image")

        axs[1].imshow(overlay)
        axs[1].axis('off')
        axs[1].set_title("Grad-CAM")

        plt.tight_layout()
        plt.show()

def _init_resnet50():
    model = resnet50()
    model.load_state_dict(resnet50(weights="DEFAULT").state_dict())
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_state_dict_path, weights_only=True))
    return model.to(device)

def _init_resnet18():
    model = resnet18()
    model.load_state_dict(resnet18(weights="DEFAULT").state_dict())
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_state_dict_path, weights_only=True))
    return model.to(device)

def _init_googlenet():
    model = googlenet(weights="DEFAULT")
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_state_dict_path, weights_only=True))
    return model.to(device)

def _init_mobilenet():
    model = mobilenet_v3_large(weights="DEFAULT")
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_state_dict_path, weights_only=True))
    return model.to(device)

def _init_squeezenet():
    model = squeezenet1_1(weights="DEFAULT")
    model.classifier[1] = nn.Conv2d(512, NUM_CLASSES, kernel_size=1)
    model.load_state_dict(torch.load(model_state_dict_path, weights_only=True))
    model.num_classes = NUM_CLASSES
    return model.to(device)

def _init_alexnet():
    model = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_state_dict_path, weights_only=True))
    return model.to(device)

def _init_convnext():
    model = convnext.convnext_tiny(weights="DEFAULT")
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_state_dict_path, weights_only=True))
    return model.to(device)

def _init_vit():
    model = vision_transformer.vit_b_16(weights=vision_transformer.ViT_B_16_Weights.IMAGENET1K_V1).to(device)
    model.heads.head = nn.Linear(model.heads.head.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_state_dict_path, weights_only=True))
    return model.to(device)

def _init_deepten():
    model = DeepTEN(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(model_state_dict_path, weights_only=True))
    return model.to(device)

def _init_efficientnet():
    model = efficientnet.efficientnet_v2_s(weights="DEFAULT")
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_state_dict_path, weights_only=True))
    return model.to(device)

def _init_swint():
    model = swin_v2_t(weights="DEFAULT")
    model.head = nn.Linear(model.head.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_state_dict_path, weights_only=True))
    return model.to(device)

def _init_deit():
    model = timm.create_model('deit_tiny_patch16_224', pretrained=True)
    model.head = nn.Linear(model.head.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_state_dict_path, weights_only=True))
    model = model.to(device)
    return model

def _init_dino():
    model = timm.create_model('vit_small_plus_patch16_dinov3_qkvb.lvd1689m', pretrained=True)
    model.reset_classifier(num_classes=NUM_CLASSES, global_pool='token')
    model = model.to(device)
    return model

def transformer_reshape_transform(tensor, model_name):
    """
    Reshapes DeiT/Swin tokens into a 2D spatial grid for Grad-CAM.
    """
    # Check if the tensor is already 4D (B, H, W, C) like in Torchvision Swin
    if len(tensor.shape) == 4:
        # Swin usually comes out as [B, H, W, C]
        # We just need to permute to [B, C, H, W]
        return tensor.permute(0, 3, 1, 2)

    # Handle 3D tensors [B, N, C] (Like DeiT or ViT)
    if len(tensor.shape) == 3:
        b, n, c = tensor.shape
        if "deit" in model_name or "vit" in model_name:
            # Remove CLS token and reshape
            grid_size = int(np.sqrt(n - 1)) 
            result = tensor[:, 1:, :].reshape(b, grid_size, grid_size, c)
            return result.permute(0, 3, 1, 2)
        else:
            # Generic 3D reshape for other transformers
            grid_size = int(np.sqrt(n))
            result = tensor.reshape(b, grid_size, grid_size, c)
            return result.permute(0, 3, 1, 2)

    return tensor

def get_target_layer(model, model_name):
    """
    Finds the appropriate target layer for Grad-CAM based on the model's name.
    """
    if model_name in ["resnet50", "resnet18"]:
        # Target the last block (BasicBlock or Bottleneck) in the last stage
        return model.layer4[-1]
    
    elif model_name == "googlenet":
        # Target the last inception block
        return model.inception5b
        
    elif model_name == "mobilenet_v3":
        # Target the last InvertedResidual block in the features
        return model.features[-1] 
        
    elif model_name == "squeezenet":
        # Target the last Fire module in the features
        return model.features[-1]
        
    elif model_name == "alexnet":
        # Target the last Conv2d layer in the features
        return model.features[-1]
        
    elif model_name == "convnext_tiny":
        # Target the last CNBlock in the last stage
        return model.features[-1][-1] 
        
        
    elif model_name == "vit":
        # For ViT, target the final layer norm in the encoder
        return model.encoder.layers[-1].norm2
    
    elif model_name == "efficientnet":
        # Target the last MBConv block in the features
        return model.features[-1]
    
    elif model_name == "swint":
        # Torchvision SwinV2: features -> [0,1,2,3,4,5,6,7]
        # Stage 7 is the last stage, containing the final blocks.
        return model.features[-1][-1].norm1
        
    elif model_name == "deit":
        # For timm deit_tiny: model.blocks is a Sequential list
        return model.blocks[-1].norm2
        
    elif model_name == "deepten":
        # --- Attempt to auto-find for DeepTEN ---
        # This is a heuristic, as DeepTEN's architecture isn't defined here.
        # We iterate to find the *last* nn.Conv2d layer in the model.
        last_conv_module = None
        last_conv_name = ""
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                last_conv_module = module
                last_conv_name = name
        
        if last_conv_module is not None:
            print(f"Warning: Automatically targeting last found nn.Conv2d for DeepTEN: '{last_conv_name}'. This may not be optimal.")
            return last_conv_module
        else:
            raise ValueError("Could not automatically determine target layer for DeepTEN. Please specify it manually in get_target_layer.")
            
    else:
        raise ValueError(f"Unknown model_name for Grad-CAM: {model_name}")

if __name__ == "__main__":
    while(True):
        main()
        img_index = random.randint(0, 10000)
        print(f"Next image index: {img_index}")
    