import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
import numpy as np
import pathlib
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

# --- Configuration ---
DATA_DIR = "data_processed_filtered/32bit" 
# Ensure this points to the output of your '2_image_converter_safe.py'
# You must have manually moved/copied the challenge folder here:
# data_processed_filtered/32bit/challenge

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_MEAN = [0.5, 0.5, 0.5]
IMG_STD = [0.5,0.5,0.5]

# --- Simple CNN Architecture ---
class TinyCNN(nn.Module):
    def __init__(self):
        super(TinyCNN, self).__init__()
        
        # Input: 3 x 224 x 224
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # -> 16 x 112 x 112
            
            # Block 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # -> 32 x 56 x 56
            
            # Block 3
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # -> 64 x 28 x 28
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 28 * 28, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 2) # Binary Classification
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# --- Dataset (Same as before) ---
class MalwareDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = pathlib.Path(root_dir)
        self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = transform
        self.samples = []
        
        for class_name, idx in self.class_to_idx.items():
            class_dir = self.root_dir / class_name
            for path in class_dir.rglob('*.npy'):
                self.samples.append((path, idx))

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img_np = np.load(path)
        tensor = torch.from_numpy(img_np).float().div(255.0)
        if len(tensor.shape) == 2: tensor = tensor.unsqueeze(0)
        tensor = tensor.repeat(3, 1, 1) 
        if self.transform: tensor = self.transform(tensor)
        return tensor, label

def main():
    print("[DeepBinary] Running Baseline Test: TinyCNN")
    
    norm = T.Normalize(mean=IMG_MEAN, std=IMG_STD)
    
    # Loaders
    datasets = {
        x: MalwareDataset(f"{DATA_DIR}/{x}", transform=norm) 
        for x in ['train', 'val', 'challenge']
    }
    
    # Check if challenge loaded
    if len(datasets['challenge']) == 0:
        print("[Error] Challenge set is empty. Copy files to data_processed_filtered/32bit/challenge")
        return

    dataloaders = {
        x: DataLoader(datasets[x], batch_size=64, shuffle=(x=='train'), num_workers=4)
        for x in datasets
    }
    
    model = TinyCNN().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    print("Starting fast training loop (5 Epochs)...")
    
    for epoch in range(5):
        print(f"\nEpoch {epoch+1}/5")
        
        # Train
        model.train()
        train_loss = 0
        for inputs, labels in tqdm(dataloaders['train'], leave=False):
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        # Evaluate Challenge
        model.eval()
        all_probs = []
        all_labels = []
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in dataloaders['challenge']:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                probs = torch.softmax(outputs, dim=1)[:, 1]
                preds = torch.argmax(outputs, dim=1)
                
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        
        chall_acc = correct / total
        try:
            chall_auc = roc_auc_score(all_labels, all_probs)
        except:
            chall_auc = 0.5
            
        print(f"   Train Loss: {train_loss/len(dataloaders['train']):.4f}")
        print(f"   CHALLENGE ACC: {chall_acc:.4f}")
        print(f"   CHALLENGE AUC: {chall_auc:.4f}")

if __name__ == "__main__":
    main()