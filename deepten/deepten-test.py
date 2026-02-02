import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from create_newdataset import LazyCropDataset
from torchvision import datasets
from torchvision.transforms import ToTensor
import torchvision.transforms as transforms
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import torchmetrics
from torch.optim.lr_scheduler import ReduceLROnPlateau
import pathlib
from deepte import get_deepten


learning_rate = 1e-3
batch_size = 128
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
writer = SummaryWriter()

modelf1 = torchmetrics.F1Score(task='multiclass' , num_classes=25).to(device)
modelprecision = torchmetrics.Precision(task='multiclass' , num_classes=25).to(device)
modelrecall = torchmetrics.Recall(task='multiclass' , num_classes=25).to(device)

#TODO Confusion Matrix


def main():
    best_loss = float('inf')
    patience = 5
    epochs_no_improvement = 0

    torch.backends.cudnn.benchmark = True
    
    #Normalize the images to the same mean and std as ImageNet
    # This is important for transfer learning    
    transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
    ])


    #dataset = BatchedCropDataset(metadata_csv="cropped_batches/labels.csv", batch_dir="cropped_batches")
    dataset = LazyCropDataset(csv_file=r"C:\Users\josia\VorarbeitVonMarcsUni\ijcnn2024-inkjet-classification\crops_active_entropy_no_overlap-350-images\labels.csv", home_path=r"C:\Users\josia\VorarbeitVonMarcsUni\ijcnn2024-inkjet-classification\\", transform=transform)
    test_dataset = LazyCropDataset(csv_file=r"C:\Users\josia\VorarbeitVonMarcsUni\ijcnn2024-inkjet-classification\crops_active_entropy_no_overlap-test-150-images\labels.csv", home_path=r"C:\Users\josia\VorarbeitVonMarcsUni\ijcnn2024-inkjet-classification\\", transform=transform_test)

    train_dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=1, shuffle=True, pin_memory=True)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, num_workers=1, pin_memory=True)

    #training_data = CustomImageDataset()

    #train_dataloader = DataLoader(training_data, batch_size=batch_size)
    #test_dataloader = DataLoader(training_data, batch_size=batch_size)

    #model = NeuralNetwork().to(device)
    model = get_deepten(pretrained=False).to(device)
    model.head[6] = nn.Linear(model.head[6].in_features, 25)  # Replace final layer
    model = model.to(device)

    
    #logits = model(torch.rand(1, 28,28))
    #pred_probab = nn.Softmax(dim=1)(logits)
    #y_pred = pred_probab.argmax(1)
    #print(f"Predicted class: {y_pred}")

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, verbose=True)

    epochs = 9999
    for t in range(epochs):
        print(f"Epoch {t+1}\n-------------------------------")
        train_loop(train_dataloader, model, loss_fn, optimizer, t, scheduler)
        test_loss = test_loop(test_dataloader, model, loss_fn, t)
        current_loss = test_loss
        if current_loss < best_loss:
            best_loss = current_loss
            epochs_no_improvement = 0
            torch.save(model, 'best_model.pth')
        else:
            epochs_no_improvement += 1
            print(f'Epochs witout improvement: {epochs_no_improvement}')
        if epochs_no_improvement >= patience:
            print("Early stopping")
            break
        writer.add_scalar('epoch', t, 0)

    torch.save(model.state_dict(), 'best_model_state_dict.pth')
    writer.close()
    print("Done!")


def train_loop(dataloader, model, loss_fn, optimizer, epoch, scheduler):
    size = len(dataloader.dataset)
    # Set the model to training mode - important for batch normalization and dropout layers
    # Unnecessary in this situation but added for best practices
    model.train()
    modelf1.reset()
    modelprecision.reset()
    modelrecall.reset()
    total_loss = 0
    correct = 0

    for batch, (X, y) in tqdm(enumerate(dataloader)):
        X, y = X.to(device), y.to(device)
        pred = model(X)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Update metrics
        pred_labels = pred.argmax(1)
        modelf1.update(pred_labels, y)
        modelprecision.update(pred_labels, y)
        modelrecall.update(pred_labels, y)
        loss_val = loss.item()
        total_loss += loss_val
        current = batch * batch_size + len(X)
        correct += (pred.argmax(1) == y).type(torch.float).sum().item()


    avg_loss = total_loss / size
    writer.add_scalar('Loss/train', avg_loss, epoch)
    train_accuracy = correct / size
    #scheduler.step(train_accuracy)

    writer.add_scalar('Accuracy/train', train_accuracy, epoch)
    print(f"Train Error: \n Accuracy: {100*train_accuracy:>0.1f}%")
    print(f"loss: {loss_val:>7f}  [{current:>5d}/{size:>5d}]")

    writer.add_scalar('F1/train', modelf1.compute(), epoch)
    writer.add_scalar('Precision/train', modelprecision.compute(), epoch)
    writer.add_scalar('Recall/train', modelrecall.compute(), epoch)


def test_loop(dataloader, model, loss_fn, epoch):
    # Set the model to evaluation mode - important for batch normalization and dropout layers
    # Unnecessary in this situation but added for best practices
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0

    # Evaluating the model with torch.no_grad() ensures that no gradients are computed during test mode
    # also serves to reduce unnecessary gradient computations and memory usage for tensors with requires_grad=True
    modelf1.reset()
    modelprecision.reset()
    modelrecall.reset()

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

            pred_labels = pred.argmax(1)
            modelf1.update(pred_labels, y)
            modelprecision.update(pred_labels, y)
            modelrecall.update(pred_labels, y)

    test_loss /= num_batches
    correct /= size
    f1 = modelf1.compute()
    precision = modelprecision.compute()
    recall = modelrecall.compute()

    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")
    writer.add_scalar('Loss/test', test_loss, epoch)
    writer.add_scalar('Accuracy/test', correct, epoch)
    writer.add_scalar('F1/test', f1, epoch)
    writer.add_scalar('Precision/test', precision, epoch)
    writer.add_scalar('Recall/test', recall, epoch)
    
    return test_loss

if __name__ == '__main__':
    main()