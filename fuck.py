import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler 
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import os
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, confusion_matrix

# --- Configuration ---
TARGET_ARCH = "32bit" 
DATA_DIR = Path(f"data_processed_filtered/{TARGET_ARCH}") 
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_data_loaders():
    data_transforms = {
        'train': transforms.Compose([
            # FIX: Force 1-channel PNGs to become 3-channel tensors for EfficientNet
            transforms.Grayscale(num_output_channels=3),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Grayscale(num_output_channels=3), # FIX here too
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    image_datasets = {x: datasets.ImageFolder(os.path.join(DATA_DIR, x),
                                              data_transforms[x])
                      for x in ['train', 'val']}
    
    dataloaders = {x: DataLoader(image_datasets[x], batch_size=BATCH_SIZE,
                                 shuffle=True, num_workers=8, pin_memory=True)
                   for x in ['train', 'val']}
                   
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes
    
    return dataloaders, dataset_sizes, class_names

def calculate_metrics(y_true, y_pred_probs, y_pred_classes):
    try:
        auc = roc_auc_score(y_true, y_pred_probs)
    except ValueError:
        auc = 0.0

    # Confusion Matrix: tn, fp, fn, tp
    cm = confusion_matrix(y_true, y_pred_classes)
    # Handle edge cases where batch might miss a class
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    else:
        # Fallback if confusion matrix is not full size
        fpr, fnr = 0.0, 0.0

    return auc, fpr, fnr

def train_model(model, criterion, optimizer, scheduler, num_epochs=25):
    dataloaders, dataset_sizes, class_names = get_data_loaders()
    scaler = GradScaler()

    print(f"Training on {TARGET_ARCH} dataset using {DEVICE}...")
    print(f"Classes: {class_names}")
    print(f"Training samples: {dataset_sizes['train']}, Val samples: {dataset_sizes['val']}")

    for epoch in range(num_epochs):
        print(f'\nEpoch {epoch+1}/{num_epochs}')
        print('-' * 10)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0
            
            epoch_labels = []
            epoch_probs = []
            epoch_preds = []

            loop = tqdm(dataloaders[phase], desc=f"{phase}", leave=True)

            for inputs, labels in loop:
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    with autocast(device_type='cuda'): 
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)

                    probs = torch.softmax(outputs, dim=1)
                    _, preds = torch.max(outputs, 1)

                    if phase == 'train':
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                loop.set_postfix(loss=loss.item())

                if phase == 'val':
                    epoch_labels.extend(labels.cpu().numpy())
                    epoch_preds.extend(preds.cpu().numpy())
                    epoch_probs.extend(probs[:, 1].detach().cpu().numpy())

            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
            
            if phase == 'val':
                auc, fpr, fnr = calculate_metrics(epoch_labels, epoch_probs, epoch_preds)
                print(f"    [Metrics] AUC: {auc:.4f} | FPR: {fpr:.4f} ({fpr*100:.2f}%) | FNR: {fnr:.4f} ({fnr*100:.2f}%)")

    return model

def main():
    model = models.efficientnet_b0(weights='IMAGENET1K_V1')
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, 2) 
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    exp_lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    try:
        model = train_model(model, criterion, optimizer, exp_lr_scheduler, num_epochs=EPOCHS)
        torch.save(model.state_dict(), f"{TARGET_ARCH}_classifier_efficientnet.pth")
        print(f"\nSuccess! Model saved.")
    except KeyboardInterrupt:
        print("\nInterrupted. Saving state.")
        torch.save(model.state_dict(), f"{TARGET_ARCH}_classifier_interrupted.pth")

if __name__ == '__main__':
    main()