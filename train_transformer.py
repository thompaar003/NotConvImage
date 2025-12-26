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
import numpy as np

# --- Configuration ---
TARGET_ARCH = "32bit" 
DATA_DIR = Path(f"data_images/{TARGET_ARCH}") 

# HARDWARE SETTINGS
# Swin-T is heavier than EfficientNet. 
# If you hit OOM errors, lower batch size to 64 or 32.
BATCH_SIZE = 32 
EPOCHS = 15
LEARNING_RATE = 0.0005 # Transformers prefer lower learning rates
IMG_SIZE = 384         # Increased resolution to capture structural details

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_data_loaders():
    data_transforms = {
        'train': transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((IMG_SIZE, IMG_SIZE)), # Higher Res
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            # Normalization specific to ImageNet (which Swin was pre-trained on)
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            # Random Erasing: Forces model to look at structure, not just entropy texture
            transforms.RandomErasing(p=0.3, scale=(0.02, 0.2)) 
        ]),
        'val': transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    image_datasets = {x: datasets.ImageFolder(os.path.join(DATA_DIR, x), data_transforms[x])
                      for x in ['train', 'val']}
    
    # Standard Shuffle Loader (since you confirmed imbalance isn't the issue)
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
        auc = 0.5

    # Explicitly handle binary case
    cm = confusion_matrix(y_true, y_pred_classes, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return auc, fpr, fnr

def train_model(model, criterion, optimizer, scheduler, num_epochs=25):
    dataloaders, dataset_sizes, class_names = get_data_loaders()
    scaler = GradScaler()

    print(f"Training Swin Transformer on {TARGET_ARCH} dataset...")
    print(f"Resolution: {IMG_SIZE}x{IMG_SIZE} | Batch Size: {BATCH_SIZE}")
    print(f"Classes: {class_names}") 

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
                print(f"    [Metrics] AUC: {auc:.4f} | FPR: {fpr:.4f} | FNR: {fnr:.4f}")

    return model

def main():
    # --- ARCHITECTURE CHANGE: Swin Transformer ---
    # Using Swin-Tiny (Swin-T) which is comparable to ResNet50 in size but 
    # much better at capturing global structure (headers vs body).
    # Pre-trained weights are critical.
    print("[Model] Loading Swin_T (Default)...")
    model = models.swin_t(weights='IMAGENET1K_V1')
    
    # Modify Head
    # Swin's head is called "head", not "classifier" or "fc"
    num_ftrs = model.head.in_features
    model.head = nn.Linear(num_ftrs, 2)
    
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    # Transformers often need Weight Decay (0.05 is standard for Swin)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.05)
    
    # Cosine Annealing is usually better for Transformers than StepLR
    exp_lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    try:
        model = train_model(model, criterion, optimizer, exp_lr_scheduler, num_epochs=EPOCHS)
        torch.save(model.state_dict(), f"{TARGET_ARCH}_classifier_swin.pth")
        print(f"\nSuccess! Model saved to {TARGET_ARCH}_classifier_swin.pth")
    except KeyboardInterrupt:
        print("\nInterrupted. Saving state.")
        torch.save(model.state_dict(), f"{TARGET_ARCH}_classifier_interrupted.pth")

if __name__ == '__main__':
    main()