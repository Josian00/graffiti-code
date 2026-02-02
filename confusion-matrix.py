import torch
from sklearn.metrics import multilabel_confusion_matrix, ConfusionMatrixDisplay, classification_report
import matplotlib.pyplot as plt
import numpy as np
from torchvision.models import resnet18, resnet50, googlenet, mobilenet_v3_large, squeezenet1_1, alexnet, AlexNet_Weights, convnext, swin_v2_t, vision_transformer, efficientnet
from torch import nn
import torchvision.transforms as transforms
from torchvision.transforms import v2
from create_newdataset import LazyMultiLabelCropDataset, LazyCropDataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from deepten import DeepTEN

model_name = "efficientnet"  # Change this to the desired model name
NUM_CLASSES = 4 # Adjust based on your dataset
model_state_dict_path = 'models_paper/efficientnetl_best_paper_test2_corrected.pth'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset_path = "F:/paper_crops_30_validation_corrected_512/labels.csv"
class_names = ['Dry-Toner', 'Liquid-Toner', 'Offset', 'Inkjet'] #["Hochdruck", "Hochdruck - Nummerierung", "Intaglio", "Intaglio - OVI", "Intaglio - Portrait", "Offset / Letterset", "unbedrucktes Papier"]#['Indigo', 'Toner', 'Offset-Security', 'Offset-Kommerziell']#["Hochdruck", "Intaglio", "Offset / Letterset", "unbedrucktes Papier"]#["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25"] #class_names = ["Hochdruck", "Hochdruck - Nummerierung", "Intaglio", "Intaglio - OVI", "Intaglio - Portrait", "Offset / Letterset", "unbedrucktes Papier"]
multilabel = True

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
    "efficientnet": lambda: _init_efficientnet()
    }

    try:
        model = model_zoo[model_name]()
    except Exception as e:
        print(f"Error initializing model {model_name}: {e}")
        return
    model.eval()

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224)),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])
    ])

    if multilabel:
        dataset = LazyMultiLabelCropDataset(csv_file=dataset_path, transform=transform_test)
    else:
        dataset = LazyCropDataset(csv_file=dataset_path, transform=transform_test)
    dataloader = DataLoader(dataset, batch_size=8, num_workers=1, pin_memory=True)

    all_preds = []
    all_targets = []

    # Evaluation loop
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
                targets = targets.to(device).float()

                pred = model(images)
                pred_labels = pred.argmax(1).int()

                pred_labels = pred.argmax(1)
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
    print(classification_report(all_targets, all_preds, target_names=class_names, zero_division=0, digits=4))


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

def _init_swin():
    model = swin_v2_t(weights="DEFAULT")
    model.head = nn.Linear(model.head.in_features, NUM_CLASSES)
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

if __name__ == "__main__":
    main()