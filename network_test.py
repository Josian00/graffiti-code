import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torchmetrics.classification
from create_newdataset import LazyCropDataset, LazyMultiLabelCropDataset
from torchvision.transforms import v2
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import torchmetrics
from torch.optim.lr_scheduler import ReduceLROnPlateau
from init_models import model_zoo
from dataclasses import dataclass
from typing import Tuple

# Backwards-compatible module-level defaults (not used when passing Config)
learning_rate = 1e-4
batch_size = 16
writer = SummaryWriter(log_dir='paper/SwinT/test_2-100-30_corrected')
NUM_CLASSES = 4
epochs = 9999
weights = True
multilabel = True
model_name = "swint"  # Change this to the desired model name
model_save_path = 'models_paper/swint_paper_test2_corrected.pth'
model_state_dict_save_path = 'models_paper/swint_best_paper_test2_corrected.pth'
dataset_csv_path= "F:/paper_crops_100_corrected/labels.csv"
test_dataset_csv_path = "F:/paper_crops_30_test_corrected/labels.csv"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Config dataclass (recommended way to pass params)
@dataclass
class Config:
    learning_rate: float = 1e-4
    batch_size: int = 16
    log_dir: str = 'paper/SWinT/test_2-100-30_corrected'
    NUM_CLASSES: int = 4
    epochs: int = 9999
    patience: int = 15
    weights: bool = True
    multilabel: bool = True
    model_name: str = 'swint'
    model_save_path: str = 'models_paper/swint_paper_test2_corrected.pth'
    model_state_dict_save_path: str = 'models_paper/swint_best_paper_test2_corrected.pth'
    dataset_csv_path: str = "F:/paper_crops_100_corrected/labels.csv"
    test_dataset_csv_path: str = "F:/paper_crops_30_test_corrected/labels.csv"


def make_metrics(num_classes: int, device: torch.device) -> Tuple[torchmetrics.classification.MulticlassF1Score, torchmetrics.classification.MulticlassPrecision, torchmetrics.classification.MulticlassRecall]:
    modelf1 = torchmetrics.classification.MulticlassF1Score(num_classes=num_classes).to(device)
    modelprecision = torchmetrics.classification.MulticlassPrecision(num_classes=num_classes).to(device)
    modelrecall = torchmetrics.classification.MulticlassRecall(num_classes=num_classes).to(device)
    return modelf1, modelprecision, modelrecall



def main(cfg: Config = Config()):

    # Immediately print to confirm main() is called
    print("Training started...", flush=True)
    
    # Unpack config
    learning_rate = cfg.learning_rate
    batch_size = cfg.batch_size
    NUM_CLASSES = cfg.NUM_CLASSES
    epochs = cfg.epochs
    patience = cfg.patience
    weights = cfg.weights
    multilabel = cfg.multilabel
    model_name = cfg.model_name
    model_save_path = cfg.model_save_path
    model_state_dict_save_path = cfg.model_state_dict_save_path
    dataset_csv_path = cfg.dataset_csv_path
    test_dataset_csv_path = cfg.test_dataset_csv_path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # create writer and metrics based on cfg
    writer = SummaryWriter(log_dir=cfg.log_dir)
    modelf1, modelprecision, modelrecall = make_metrics(NUM_CLASSES, device)

    epochs_no_improvement = 0
    best_f1 = 0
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
        print(f"Error loading datasets: {e}", flush=True)
        return

    try:
        model = model_zoo[model_name](device, NUM_CLASSES)
    except Exception as e:
        print(f"Error initializing model {model_name}: {e}", flush=True)
        return

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3) #, verbose=True

    if weights:
        class_weights = calculate_weights(dataset, cfg, device)
    else:
        class_weights = torch.ones(NUM_CLASSES, dtype=torch.float32, device=device)
    try:
        if multilabel:
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=class_weights) 

            for t in range(epochs):
                print(f"Epoch {t+1}\n-------------------------------", flush=True)
                train_loop(train_dataloader, model, loss_fn, optimizer, t, scheduler, cfg, writer, (modelf1, modelprecision, modelrecall), device)
                test_f1 = test_loop(test_dataloader, model, loss_fn, t, cfg, writer, (modelf1, modelprecision, modelrecall), device)
                current_f1 = test_f1
                if current_f1 > best_f1:
                    best_f1 = current_f1
                    epochs_no_improvement = 0
                    torch.save(model, model_save_path)
                    torch.save(model.state_dict(), model_state_dict_save_path)
                else:
                    epochs_no_improvement += 1
                    print(f'Epochs witout improvement: {epochs_no_improvement}', flush=True)
                if epochs_no_improvement >= patience:
                    print("Early stopping", flush=True)
                    break
                writer.add_scalar('epoch', t, 0)

            writer.close()
            print("Done!", flush=True)
            
        else:
            loss_fn = nn.CrossEntropyLoss(weight=class_weights)

            for t in range(epochs):
                print(f"Epoch {t+1}\n-------------------------------", flush=True)
                train_loop(train_dataloader, model, loss_fn, optimizer, t, scheduler, cfg, writer, (modelf1, modelprecision, modelrecall), device)
                test_f1 = test_loop(test_dataloader, model, loss_fn, t, cfg, writer, (modelf1, modelprecision, modelrecall), device)
                current_f1 = test_f1
                if current_f1 > best_f1:
                    best_f1 = current_f1
                    epochs_no_improvement = 0
                    torch.save(model, model_save_path)
                    torch.save(model.state_dict(), model_state_dict_save_path)
                else:
                    epochs_no_improvement += 1
                    print(f'Epochs witout improvement: {epochs_no_improvement}', flush=True)
                if epochs_no_improvement >= patience:
                    print("Early stopping", flush=True)
                    break
                writer.add_scalar('epoch', t, 0)

            writer.close()
            print("Done!", flush=True)
    except Exception as e:
        print(f"Error during training/testing: {e}", flush=True)
        return

    print(f"Finished training {model_name}. Clearing memory...", flush=True)
    del model
    torch.cuda.empty_cache()

    return

def train_loop(dataloader, model, loss_fn, optimizer, epoch, scheduler, cfg: Config, writer: SummaryWriter, metrics: Tuple, device: torch.device):
    size = len(dataloader.dataset)
    model.train()
    modelf1, modelprecision, modelrecall = metrics
    modelf1.reset()
    modelprecision.reset()
    modelrecall.reset()

    total_loss, correct = 0, 0

    for batch, (X, y) in tqdm(enumerate(dataloader), total=len(dataloader), desc="Training", colour="cyan", mininterval=50, maxinterval=100):
        X, y = X.to(device), y.to(device)
        pred = model(X)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Update metrics
        if cfg.multilabel:
            pred_labels = (torch.sigmoid(pred) > 0.5).int()
        else:
            pred_labels = pred.argmax(1)
        y = y.int()
        modelf1.update(pred_labels, y)
        modelprecision.update(pred_labels, y)
        modelrecall.update(pred_labels, y)
        loss_val = loss.item()
        total_loss += loss_val
        current = batch * cfg.batch_size + len(X)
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
    }, epoch, writer)

    print(f"loss: {loss_val:>7f}  [{current:>5d}/{size:>5d}]", flush=True)
    print(f"Train F1: {modelf1.compute():.4f}", flush=True)


def test_loop(dataloader, model, loss_fn, epoch, cfg: Config, writer: SummaryWriter, metrics: Tuple, device: torch.device):
    model.eval()
    modelf1, modelprecision, modelrecall = metrics
    modelf1.reset()
    modelprecision.reset()
    modelrecall.reset()

    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0
    
    with torch.no_grad():
        for batch, (X, y) in tqdm(enumerate(dataloader), total=len(dataloader), desc="Testing", colour="green", mininterval=10, maxinterval=100):
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            if cfg.multilabel:
                pred_labels = (torch.sigmoid(pred) > 0.5).int()
            else:
                pred_labels = pred.argmax(1)
            y = y.int()
            if cfg.multilabel:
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
    }, epoch, writer)

    print(f"Test F1: {modelf1.compute():.4f}", flush=True)
    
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


def calculate_weights(dataset, cfg: Config, device: torch.device):
    class_counts = torch.zeros(cfg.NUM_CLASSES, dtype=torch.float32)
    if cfg.multilabel:
        for _, labels in dataset:
            class_counts += labels.float()
    else:
        for _, label in dataset:
            class_counts[label] += 1

    total_samples = class_counts.sum()
    class_weights = total_samples / (cfg.NUM_CLASSES * class_counts)
    print(f"Class weights: {class_weights}", flush=True)
    
    return class_weights.to(device)

def write_metrics_to_tensorboard(metrics, epoch, writer: SummaryWriter):
    for key, value in metrics.items():
        writer.add_scalar(f'{key}', value, epoch)