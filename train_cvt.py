import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, CvtForImageClassification
from tqdm.auto import tqdm
import os
import numpy as np
import pathlib
import sys
import copy
import argparse
import torchvision.transforms as T
from sklearn.metrics import roc_auc_score, confusion_matrix

# --- Defaults ---
DEFAULT_MODEL = "microsoft/cvt-13"
IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD = [0.229, 0.224, 0.225]

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# --- Dataset Class ---
class MalwareDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = pathlib.Path(root_dir)
        if not self.root_dir.exists():
            print(f"[Error] Directory not found: {self.root_dir}")
            sys.exit(1)
            
        self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        self.transform = transform
        self.samples = []
        
        print(f"Scanning {root_dir}...")
        for class_name, idx in self.class_to_idx.items():
            class_dir = self.root_dir / class_name
            for path in class_dir.rglob('*.npy'):
                self.samples.append((path, idx))
                
        if not self.samples:
            print(f"[Warning] No .npy files found in {root_dir}")
        else:
            print(f"  Found {len(self.samples)} images across {len(self.classes)} classes.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        
        # 1. Load Raw
        img_np = np.load(path)
        
        # 2. Convert to Float Tensor [0, 1]
        tensor = torch.from_numpy(img_np).float().div(255.0)
        
        # 3. Ensure 3 Channels
        if len(tensor.shape) == 2:
            tensor = tensor.unsqueeze(0)
        tensor = tensor.repeat(3, 1, 1) 
        
        # 4. Normalize
        if self.transform:
            tensor = self.transform(tensor)
            
        return tensor, label

# --- Training Function ---
def train_model(model, dataloaders, criterion, optimizer, num_epochs, phase_name, save_dir):
    best_acc = 0.0
    best_auc = 0.0
    
    # We only save the best model based on Validation Accuracy to prevent overfitting to Challenge
    best_model_wts = copy.deepcopy(model.state_dict())
    
    for epoch in range(num_epochs):
        print(f'\n[{phase_name}] Epoch {epoch+1}/{num_epochs}')
        print("-" * 20)
        
        # Phases: Train -> Val -> Challenge (if available)
        for phase in ['train', 'val', 'challenge']:
            if phase not in dataloaders:
                continue

            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0
            
            all_labels = []
            all_probs = [] # For AUC

            # Iterate over data
            # Use tqdm for progress bar
            pbar = tqdm(dataloaders[phase], desc=f"{phase:<9}", leave=False)
            
            for inputs, labels in pbar:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(pixel_values=inputs)
                    logits = outputs.logits
                    loss = criterion(logits, labels)
                    
                    # Get probabilities for AUC (Softmax)
                    probs = torch.nn.functional.softmax(logits, dim=1)
                    # Assuming class index 1 is the positive class (Malware)
                    # Check your classes: usually ['goodware', 'malware'] -> 0, 1
                    malware_probs = probs[:, 1]
                    
                    _, preds = torch.max(logits, 1)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                # Stats
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                
                # Collect for Metrics
                if phase != 'train':
                    all_labels.extend(labels.cpu().numpy())
                    all_probs.extend(malware_probs.detach().cpu().numpy())

            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)
            
            # Calculate AUC for Val and Challenge
            epoch_auc = 0.0
            if phase != 'train' and len(set(all_labels)) > 1:
                try:
                    epoch_auc = roc_auc_score(all_labels, all_probs)
                except Exception as e:
                    print(f" [Warning] AUC Calc failed: {e}")
            
            # Print Epoch Stats
            if phase == 'train':
                 print(f"{phase:<9} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")
            else:
                 print(f"{phase:<9} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f} AUC: {epoch_auc:.4f}")

            # Deep Copy Best Model (Based on Validation Accuracy)
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                
                # Save checkpoint immediately
                torch.save(best_model_wts, os.path.join(save_dir, f"{phase_name}_best.pth"))

    print(f'Best Val Acc: {best_acc:.4f}')
    model.load_state_dict(best_model_wts)
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True, help="Path to processed data root (e.g. data_processed/32bit)")
    parser.add_argument('--challenge_dir', type=str, default=None, help="Path to challenge data root")
    parser.add_argument('--save_dir', type=str, default='checkpoints', help="Directory to save models")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    
    normalization = T.Normalize(mean=IMG_MEAN, std=IMG_STD)

    # 1. Setup Datasets
    image_datasets = {}
    
    # Train/Val are expected inside data_dir
    for x in ['train', 'val']:
        path = os.path.join(args.data_dir, x)
        if os.path.exists(path):
            image_datasets[x] = MalwareDataset(path, transform=normalization)
        else:
            print(f"[Critical] Missing directory: {path}")
            return

    # Challenge is optional
    if args.challenge_dir and os.path.exists(args.challenge_dir):
        print(f"Adding Challenge Dataset from: {args.challenge_dir}")
        image_datasets['challenge'] = MalwareDataset(args.challenge_dir, transform=normalization)
    
    # Dataloaders
    dataloaders = {
        x: DataLoader(image_datasets[x], batch_size=32, 
                      shuffle=(x=='train'), num_workers=4)
        for x in image_datasets.keys()
    }
    
    class_names = image_datasets['train'].classes
    print(f"Classes: {class_names}")
    
    # Ensure 'malware' is index 1 for AUC calculation
    if 'malware' in class_names:
        malware_idx = class_names.index('malware')
        print(f"Malware Index: {malware_idx} (AUC target)")
    else:
        print("[Warning] 'malware' class not found. AUC might be inverted.")

    # 2. Initialize Model
    print(f"Initializing {DEFAULT_MODEL}...")
    model = CvtForImageClassification.from_pretrained(
        DEFAULT_MODEL,
        num_labels=len(class_names),
        ignore_mismatched_sizes=True,
        id2label={i: c for i, c in enumerate(class_names)},
        label2id={c: i for i, c in enumerate(class_names)}
    )
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    # 3. Phase 1: Warmup (Head Only)
    print("\n=== PHASE 1: WARMUP (Head Only) ===")
    for param in model.cvt.parameters():
        param.requires_grad = False
        
    optimizer = optim.AdamW(model.classifier.parameters(), lr=1e-3)
    model = train_model(model, dataloaders, criterion, optimizer, 
                        num_epochs=3, phase_name="Warmup", save_dir=args.save_dir)

    # 4. Phase 2: Fine-Tuning (Full Model)
    print("\n=== PHASE 2: FINE-TUNING (Full Model) ===")
    for param in model.parameters():
        param.requires_grad = True
        
    # Low LR for fine-tuning
    optimizer = optim.AdamW(model.parameters(), lr=2e-5)
    model = train_model(model, dataloaders, criterion, optimizer, 
                        num_epochs=10, phase_name="Finetune", save_dir=args.save_dir)

    # 5. Save Final
    final_path = os.path.join(args.save_dir, "final_model")
    print(f"Saving final model to {final_path}...")
    model.save_pretrained(final_path)

if __name__ == '__main__':
    main()