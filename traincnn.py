import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler, Dataset
import os
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, confusion_matrix
import numpy as np
from PIL import Image

# --- Configuration ---
TARGET_ARCH = "32bit" 
DATA_DIR = Path(f"data_processed_filtered/{TARGET_ARCH}") 
CHALLENGE_DIR = Path("data_separated/32bit/challenge") 

# SETTINGS
BATCH_SIZE = 128
EPOCHS = 20
LEARNING_RATE = 0.001
IMG_SIZE = 256 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# OOM Safety for Challenge Loader
MEMMAP_THRESHOLD = 100 * 1024 * 1024 
Image.MAX_IMAGE_PIXELS = None 

# --- 1. THE MODEL (Custom Texture CNN) ---
class MalwareCNN(nn.Module):
    def __init__(self):
        super(MalwareCNN, self).__init__()
        # Block 1
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        # Block 2
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        # Block 3
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        # Block 4
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        # Classifier
        self.flatten = nn.Flatten()
        self.fc = nn.Sequential(
            nn.Linear(256 * 16 * 16, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 2)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x

# --- 2. DATA UTILS ---
def get_width(file_size_kb):
    if file_size_kb < 10: return 32
    if file_size_kb < 30: return 64
    if file_size_kb < 60: return 128
    if file_size_kb < 100: return 256
    if file_size_kb < 200: return 384
    if file_size_kb < 1000: return 512
    if file_size_kb < 1500: return 1024
    return 2048

class ChallengeDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.file_paths = [p for p in self.root_dir.rglob("*") if p.is_file()]
        self.class_map = {'goodware': 0, 'malware': 1, 'benign': 0, 'malicious': 1}

    def __len__(self):
        return len(self.file_paths)

    def get_label(self, path):
        for part in path.parts:
            if part.lower() in self.class_map:
                return self.class_map[part.lower()]
        return -1 # Unknown

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        label = self.get_label(file_path)
        
        try:
            file_stat = os.stat(file_path)
            file_size = file_stat.st_size
            
            if file_size == 0:
                img = Image.new('L', (IMG_SIZE, IMG_SIZE), 0)
            else:
                file_size_kb = file_size / 1024
                width = get_width(file_size_kb)
                height = file_size // width
                
                if height == 0:
                    with open(file_path, 'rb') as f:
                        data = np.frombuffer(f.read(), dtype=np.uint8)
                    pad_len = width - len(data)
                    data = np.pad(data, (0, pad_len), 'constant')
                    img_array = data.reshape((1, width))
                elif file_size > MEMMAP_THRESHOLD:
                    img_array = np.memmap(file_path, dtype=np.uint8, mode='r', shape=(height, width))
                else:
                    with open(file_path, 'rb') as f:
                        data = np.frombuffer(f.read(height * width), dtype=np.uint8)
                    img_array = data.reshape((height, width))

                img = Image.fromarray(img_array, 'L')
                if isinstance(img_array, np.memmap): del img_array

            if self.transform:
                img = self.transform(img)

            return img, label

        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return torch.zeros((3, IMG_SIZE, IMG_SIZE)), -1

def get_loaders():
    norm_stats = ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]) # Texture CNN Normalization

    ts_train = transforms.Compose([
        transforms.Grayscale(3), transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        transforms.ToTensor(), transforms.Normalize(*norm_stats)
    ])
    ts_val = transforms.Compose([
        transforms.Grayscale(3), transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(), transforms.Normalize(*norm_stats)
    ])

    # 1. Train/Val Loaders
    image_datasets = {x: datasets.ImageFolder(os.path.join(DATA_DIR, x), ts_train if x=='train' else ts_val)
                      for x in ['train', 'val']}
    
    # Balancing
    targets = image_datasets['train'].targets
    class_counts = np.bincount(targets)
    weights = 1. / class_counts
    samples_weights = [weights[t] for t in targets]
    sampler = WeightedRandomSampler(samples_weights, len(samples_weights))

    train_loader = DataLoader(image_datasets['train'], batch_size=BATCH_SIZE, sampler=sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(image_datasets['val'], batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    # 2. Challenge Loader
    challenge_ds = ChallengeDataset(CHALLENGE_DIR, transform=ts_val)
    # Batch size halved for challenge to be safe with mem usage on large files
    challenge_loader = DataLoader(challenge_ds, batch_size=BATCH_SIZE//2, shuffle=False, num_workers=4, pin_memory=True)

    return train_loader, val_loader, challenge_loader, len(image_datasets['train'])

def calculate_metrics(y_true, y_probs, y_preds):
    valid = [i for i, x in enumerate(y_true) if x != -1]
    if not valid: return 0, 0, 0, 0
    
    y_true = [y_true[i] for i in valid]
    y_probs = [y_probs[i] for i in valid]
    y_preds = [y_preds[i] for i in valid]

    try: auc = roc_auc_score(y_true, y_probs)
    except: auc = 0.5
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_preds, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    acc = (tp + tn) / (tp + tn + fp + fn)
    
    return acc, auc, fpr, fnr

# --- 3. MAIN LOOP ---
def main():
    train_loader, val_loader, challenge_loader, train_size = get_loaders()
    model = MalwareCNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # Decay LR based on validation plateaus could be better, but step is fine
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    print(f"Training on {TARGET_ARCH} | Custom CNN @ {IMG_SIZE}x{IMG_SIZE}")
    print(f"Train Size: {train_size} | Validation Size: {len(val_loader.dataset)} | Challenge Files: {len(challenge_loader.dataset)}")

    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        print(f'\nEpoch {epoch+1}/{EPOCHS}')
        print('-' * 30)

        # --- 1. TRAINING ---
        model.train()
        run_loss, run_corr = 0.0, 0
        loop = tqdm(train_loader, desc="Train", leave=False)
        
        for inputs, labels in loop:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            run_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            run_corr += torch.sum(preds == labels.data)
            loop.set_postfix(loss=loss.item())
        
        scheduler.step()
        epoch_loss = run_loss / train_size
        epoch_acc = run_corr.double() / train_size
        print(f"| Train      | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}")

        # --- 2. VALIDATION (Used for Model Selection) ---
        model.eval()
        val_labels, val_probs, val_preds = [], [], []
        run_loss = 0.0
        
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="Validation", leave=False):
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                probs = torch.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)
                
                run_loss += loss.item() * inputs.size(0)
                val_labels.extend(labels.cpu().numpy())
                val_probs.extend(probs[:, 1].cpu().numpy())
                val_preds.extend(preds.cpu().numpy())

        val_acc, val_auc, val_fpr, val_fnr = calculate_metrics(val_labels, val_probs, val_preds)
        print(f"| Validation | AUC:  {val_auc:.4f} | Acc: {val_acc:.4f} | FPR: {val_fpr:.4f}")

        # Save best model based on Validation Accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f"{TARGET_ARCH}_best_val_model.pth")

        # --- 3. CHALLENGE TEST (Pure Monitoring) ---
        if len(challenge_loader.dataset) > 0:
            chal_labels, chal_probs, chal_preds = [], [], []
            
            with torch.no_grad():
                for inputs, labels in tqdm(challenge_loader, desc="Challenge", leave=False):
                    inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                    outputs = model(inputs)
                    
                    probs = torch.softmax(outputs, dim=1)
                    _, preds = torch.max(outputs, 1)
                    
                    chal_labels.extend(labels.cpu().numpy())
                    chal_probs.extend(probs[:, 1].cpu().numpy())
                    chal_preds.extend(preds.cpu().numpy())

            chal_acc, chal_auc, chal_fpr, chal_fnr = calculate_metrics(chal_labels, chal_probs, chal_preds)
            print(f"| Challenge  | AUC:  {chal_auc:.4f} | Acc: {chal_acc:.4f} | FPR: {chal_fpr:.4f} | FNR: {chal_fnr:.4f}")
            
            # Optional: Alert if overfitting (Val goes up, Challenge goes down)
            if val_acc > 0.90 and chal_acc < 0.60:
                print("  [!] Warning: Possible Overfitting detected on Challenge set.")

    torch.save(model.state_dict(), f"{TARGET_ARCH}_final_model.pth")
    print("\nTraining Complete.")

if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()