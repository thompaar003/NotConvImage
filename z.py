import torch
import torch.nn as nn
import torch.optim as optim
# REMOVED: from torch.amp import autocast, GradScaler (Causes ROCm instability)
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, WeightedRandomSampler
import os
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, confusion_matrix
import numpy as np

# --- Configuration ---
TARGET_ARCH = "32bit" 
DATA_DIR = Path(f"data_processed_efficient/{TARGET_ARCH}") 

# HARDWARE SETTINGS
BATCH_SIZE = 64        # Safe size for 16GB VRAM + EfficientNet
EPOCHS = 15
LEARNING_RATE = 0.001  # Standard for EfficientNet
IMG_SIZE = 224         # Native B0 resolution (Downscales from your 384px images)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_data_loaders():
    data_transforms = {
        'train': transforms.Compose([
            transforms.Grayscale(num_output_channels=3), # Force RGB
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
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
    
    # --- BIAS CORRECTION: WeightedSampler ---
    # This ensures every batch is ~50% Malware / 50% Goodware
    train_dataset = image_datasets['train']
    targets = train_dataset.targets
    class_counts = np.bincount(targets)
    class_weights = 1. / class_counts
    sample_weights = [class_weights[t] for t in targets]
    
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

    print(f"[Data] Class Counts: {class_counts}")
    print(f"[Data] Balancing Weights: {class_weights}")

    # Workers set to 4 to avoid memory contention
    dataloaders = {
        'train': DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler, 
                            num_workers=4, pin_memory=True),
        'val': DataLoader(image_datasets['val'], batch_size=BATCH_SIZE, shuffle=False, 
                          num_workers=4, pin_memory=True)
    }
                   
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes
    
    return dataloaders, dataset_sizes, class_names

def calculate_metrics(y_true, y_pred_probs, y_pred_classes):
    try:
        auc = roc_auc_score(y_true, y_pred_probs)
    except ValueError:
        auc = 0.5

    cm = confusion_matrix(y_true, y_pred_classes, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return auc, fpr, fnr

def train_model(model, criterion, optimizer, scheduler, num_epochs=25):
    dataloaders, dataset_sizes, class_names = get_data_loaders()
    # REMOVED: scaler = GradScaler()

    print(f"Training EfficientNet-B0 on {TARGET_ARCH}...")
    print(f"Mode: Float32 (Stable) | Resolution: {IMG_SIZE}x{IMG_SIZE}")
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
                    # Standard Forward Pass (No Autocast)
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)

                    probs = torch.softmax(outputs, dim=1)
                    _, preds = torch.max(outputs, 1)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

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
    print("[Model] Loading EfficientNet-B0...")
    model = models.efficientnet_b0(weights='IMAGENET1K_V1')
    
    # Modify Classifier Head
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, 2) 
    
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    exp_lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    try:
        model = train_model(model, criterion, optimizer, exp_lr_scheduler, num_epochs=EPOCHS)
        torch.save(model.state_dict(), f"{TARGET_ARCH}_efficientnet_safe.pth")
        print(f"\nSuccess! Model saved to {TARGET_ARCH}_efficientnet_safe.pth")
    except KeyboardInterrupt:
        print("\nInterrupted. Saving state.")
        torch.save(model.state_dict(), f"{TARGET_ARCH}_efficientnet_interrupted.pth")

if __name__ == '__main__':
    main()