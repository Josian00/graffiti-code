import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torchmetrics.classification
from create_newdataset import LazyCropDataset, LazyMultiLabelCropDataset
from torchvision.models import resnet18, resnet50, googlenet, mobilenet_v3_large, squeezenet1_1, alexnet, AlexNet_Weights, convnext, swin_v2_t, vision_transformer, efficientnet
from torchvision.transforms import v2
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import torchmetrics
from torch.optim.lr_scheduler import ReduceLROnPlateau
from deepten import DeepTEN

learning_rate = 1e-4
batch_size = 16
writer = SummaryWriter(log_dir='paper/SwinT/test_1-100-30_corrected')
NUM_CLASSES = 4
epochs = 9999
weights = True
multilabel = True
model_name = "swint"  # Change this to the desired model name
model_save_path = 'models_paper/swint_paper_test1_corrected.pth'
model_state_dict_save_path = 'models_paper/swint_best_paper_test1_corrected.pth'
dataset_csv_path= "F:/paper_crops_100_corrected/labels.csv"
test_dataset_csv_path = "F:/paper_crops_30_test_corrected/labels.csv"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
modelf1 = torchmetrics.classification.MulticlassF1Score(num_classes=NUM_CLASSES).to(device)
modelprecision = torchmetrics.classification.MulticlassPrecision(num_classes=NUM_CLASSES).to(device)
modelrecall = torchmetrics.classification.MulticlassRecall(num_classes=NUM_CLASSES).to(device)


def main():
    epochs_no_improvement = 0
    best_f1 = 0
    patience = 15
    torch.backends.cudnn.benchmark = True

    transform = load_transforms(type='train')   
    transform_test = load_transforms(type='test')

    try:
        if multilabel:
            dataset = LazyMultiLabelCropDataset(csv_file=dataset_csv_path, transform=transform)
            test_dataset = LazyMultiLabelCropDataset(csv_file=test_dataset_csv_path, transform=transform_test)
        else:
            dataset = LazyCropDataset(csv_file=dataset_csv_path, transform=transform)
            test_dataset = LazyCropDataset(csv_file=test_dataset_csv_path, transform=transform_test)
        train_dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=1, shuffle=True, pin_memory=True)
        test_dataloader = DataLoader(test_dataset, batch_size=batch_size, num_workers=1, pin_memory=True)
    except Exception as e:
        print(f"Error loading datasets: {e}")
        return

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

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3) #, verbose=True

    if weights:
        class_weights = torch.tensor([0.6538, 1.3710, 0.8333, 1.8478], dtype=torch.float32).to(device) #calculate_weights(dataset) #torch.tensor([ 3.3751,  3.8020,  0.4070, 15.8209,  1.3943,  0.3951,  1.4869], dtype=torch.float32).to(device)
        #class_weights = torch.tensor([2.7584, 0.5636, 0.7006, 2.2955], dtype=torch.float32).to(device)
        #class_weights = torch.tensor([0.5, 1.0, 0.5, 0.25, 0.5], dtype=torch.float32).to(device)
    else:
        class_weights = torch.ones(NUM_CLASSES, dtype=torch.float32, device=device)
    try:
        if multilabel:
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=class_weights) 

            epochs = 9999
            for t in range(epochs):
                print(f"Epoch {t+1}\n-------------------------------")
                train_loop(train_dataloader, model, loss_fn, optimizer, t, scheduler)
                test_f1 = test_loop(test_dataloader, model, loss_fn, t)
                current_f1 = test_f1
                if current_f1 > best_f1:
                    best_f1 = current_f1
                    epochs_no_improvement = 0
                    torch.save(model, model_save_path)
                    torch.save(model.state_dict(), model_state_dict_save_path)

                else:
                    epochs_no_improvement += 1
                    print(f'Epochs witout improvement: {epochs_no_improvement}')
                if epochs_no_improvement >= patience:
                    print("Early stopping")
                    break
                writer.add_scalar('epoch', t, 0)

            writer.close()
            print("Done!")
            
        else:
            loss_fn = nn.CrossEntropyLoss(weight=class_weights)

            epochs = 9999
            for t in range(epochs):
                print(f"Epoch {t+1}\n-------------------------------")
                train_loop(train_dataloader, model, loss_fn, optimizer, t, scheduler)
                test_f1 = test_loop(test_dataloader, model, loss_fn, t)
                current_f1 = test_f1
                if current_f1 > best_f1:
                    best_f1 = current_f1
                    epochs_no_improvement = 0
                    torch.save(model, model_save_path)
                    torch.save(model.state_dict(), model_state_dict_save_path)
                else:
                    epochs_no_improvement += 1
                    print(f'Epochs witout improvement: {epochs_no_improvement}')
                if epochs_no_improvement >= patience:
                    print("Early stopping")
                    break
                writer.add_scalar('epoch', t, 0)

            writer.close()
            print("Done!")
    except Exception as e:
        print(f"Error during training/testing: {e}")
        return

    print(f"Finished training {model_name}. Clearing memory...")
    del model
    torch.cuda.empty_cache()

    return

def train_loop(dataloader, model, loss_fn, optimizer, epoch, scheduler):
    size = len(dataloader.dataset)
    model.train()
    modelf1.reset()
    modelprecision.reset()
    modelrecall.reset()

    total_loss, correct = 0, 0

    for batch, (X, y) in tqdm(enumerate(dataloader), total=len(dataloader), desc="Training", colour="cyan"):
        X, y = X.to(device), y.to(device)
        pred = model(X)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Update metrics
        if multilabel:
            pred_labels = (torch.sigmoid(pred) > 0.5).int()
        else:
            pred_labels = pred.argmax(1)
        y = y.int()
        modelf1.update(pred_labels, y)
        modelprecision.update(pred_labels, y)
        modelrecall.update(pred_labels, y)
        loss_val = loss.item()
        total_loss += loss_val
        current = batch * batch_size + len(X)
        correct += (pred_labels == y).float().mean().item() * X.size(0)



    avg_loss = total_loss / size
    train_accuracy = correct / size
    scheduler.step(modelf1.compute())
    write_metrics_to_tensorboard({
        'Loss/Train': avg_loss,
        'Accuracy/Train': train_accuracy,
        'F1/Train': modelf1.compute(),
        'Precision/Train': modelprecision.compute(),
        'Recall/Train': modelrecall.compute()
    }, epoch)

    print(f"loss: {loss_val:>7f}  [{current:>5d}/{size:>5d}]")
    print(f"Train F1: {modelf1.compute():.4f}")


def test_loop(dataloader, model, loss_fn, epoch):
    model.eval()
    modelf1.reset()
    modelprecision.reset()
    modelrecall.reset()

    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0
    
    with torch.no_grad():
        for batch, (X, y) in tqdm(enumerate(dataloader), total=len(dataloader), desc="Testing", colour="green"):
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            if multilabel:
                pred_labels = (torch.sigmoid(pred) > 0.5).int()
            else:
                pred_labels = pred.argmax(1)
            y = y.int()
            if multilabel:
                correct += (pred_labels == y).float().mean().item() * X.size(0)
            else:
                correct += (pred_labels == y).float().sum().item()


            modelf1.update(pred_labels, y)
            modelprecision.update(pred_labels, y)
            modelrecall.update(pred_labels, y)

    test_loss /= num_batches
    correct /= size

    write_metrics_to_tensorboard({
        'Loss/Test': test_loss,
        'Accuracy/Test': correct,
        'F1/Test': modelf1.compute(),
        'Precision/Test': modelprecision.compute(),
        'Recall/Test': modelrecall.compute()
    }, epoch)

    print(f"Test F1: {modelf1.compute():.4f}")
    
    return modelf1.compute()

def load_transforms(type='train'):
    if type == 'train':
        transform = v2.Compose([
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            v2.RandomRotation([0, 360]),
            v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.3),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            #v2.RandomCrop((112, 112)),
            #v2.GaussianNoise(),
            v2.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
            #, v2.Resize((518,518), interpolation=v2.InterpolationMode.BILINEAR)  # Resize to 518x518
        ])
    elif type == 'test':
        transform = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
            #, v2.Resize((518,518), interpolation=v2.InterpolationMode.BILINEAR)
        ])
    else:
        raise ValueError("Invalid transform type. Use 'train' or 'test'.")

    return transform


def calculate_weights(dataset):
    class_counts = torch.zeros(NUM_CLASSES, dtype=torch.float32)
    if multilabel:
        for _, labels in dataset:
            class_counts += labels.float()
    else:
        for _, label in dataset:
            class_counts[label] += 1

    total_samples = class_counts.sum()
    class_weights = total_samples / (NUM_CLASSES * class_counts)
    print(f"Class weights: {class_weights}")
    
    return class_weights.to(device)

def write_metrics_to_tensorboard(metrics, epoch):
    for key, value in metrics.items():
        writer.add_scalar(f'{key}', value, epoch)

def _init_resnet50():
    model = resnet50()
    model.load_state_dict(resnet50(weights="DEFAULT").state_dict())
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model.to(device)

def _init_resnet18():
    model = resnet18()
    model.load_state_dict(resnet18(weights="DEFAULT").state_dict())
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model.to(device)

def _init_googlenet():
    model = googlenet(weights="DEFAULT")
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model.to(device)

def _init_mobilenet():
    model = mobilenet_v3_large(weights="DEFAULT")
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, NUM_CLASSES)
    return model.to(device)

def _init_squeezenet():
    model = squeezenet1_1(weights="DEFAULT")
    model.classifier[1] = nn.Conv2d(512, NUM_CLASSES, kernel_size=1)
    model.num_classes = NUM_CLASSES
    return model.to(device)

def _init_alexnet():
    model = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, NUM_CLASSES)
    return model.to(device)

def _init_convnext():
    model = convnext.convnext_tiny(weights="DEFAULT")
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, NUM_CLASSES)
    return model.to(device)

def _init_efficientnet():
    model = efficientnet.efficientnet_v2_s(weights="DEFAULT")
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
    return model.to(device)

def _init_swin():
    model = swin_v2_t(weights="DEFAULT")
    model.head = nn.Linear(model.head.in_features, NUM_CLASSES)
    return model.to(device)

def _init_vit():
    model = vision_transformer.vit_b_16(weights=vision_transformer.ViT_B_16_Weights.IMAGENET1K_V1).to(device)
    model.heads.head = nn.Linear(model.heads.head.in_features, NUM_CLASSES)
    return model.to(device)

def _init_deepten():
    model = DeepTEN(num_classes=NUM_CLASSES)
    model.to(device)
    return model

def _init_swint():
    model = swin_v2_t(weights='DEFAULT').to(device)
    model.head = nn.Linear(model.head.in_features, NUM_CLASSES)
    model = model.to(device)
    return model


if __name__ == '__main__':
    main()
    '''writer = SummaryWriter(log_dir='paper/ConvNeXt/test_2-100-30_corrected')
    model_name = "convnext_tiny"  # Change this to the desired model name
    model_save_path = 'models_paper/convnext_tiny_paper_test2_corrected.pth'
    model_state_dict_save_path = 'models_paper/convnext_tiny_best_paper_test2_corrected.pth'
    main()
    writer = SummaryWriter(log_dir='paper/DeepTEN/test_2-100-30_corrected')
    model_name = "deepten"  # Change this to the desired model name
    model_save_path = 'models_paper/deepten_paper_test2_corrected.pth'
    model_state_dict_save_path = 'models_paper/deepten_best_paper_test2_corrected.pth'
    main()
    writer = SummaryWriter(log_dir='paper/EfficientNet_V2l/test_2-100-30_corrected')
    model_name = "efficientnet"  # Change this to the desired model name
    model_save_path = 'models_paper/efficientnetl_paper_test2_corrected.pth'
    model_state_dict_save_path = 'models_paper/efficientnetl_best_paper_test2_corrected.pth'
    main()
    writer = SummaryWriter(log_dir='paper/GoogLeNet/test_2-100-30_corrected')
    model_name = "googlenet"  # Change this to the desired model name
    model_save_path = 'models_paper/googlenet_paper_test2_corrected.pth'
    model_state_dict_save_path = 'models_paper/googlenet_best_paper_test2_corrected.pth'
    main()
    writer = SummaryWriter(log_dir='paper/MobileNet_V3/test_2-100-30_corrected')
    model_name = "mobilenet_v3"  # Change this to the desired model name
    model_save_path = 'models_paper/mobilenet_v3_paper_test2_corrected.pth'
    model_state_dict_save_path = 'models_paper/mobilenet_v3_best_paper_test2_corrected.pth'
    main()'''