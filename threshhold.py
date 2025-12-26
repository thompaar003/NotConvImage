import torch
import numpy as np
from transformers import CvtForImageClassification
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
from pathlib import Path
from sklearn.metrics import accuracy_score, confusion_matrix

# --- Config ---
BASE_MODEL_NAME = "microsoft/cvt-13"
# Point directly to your best checkpoint file
CHECKPOINT_PATH = "32bit_final_checkpoints/Finetune_best.pth" 
DATA_DIR = "data_processed_filtered/32bit/challenge"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class SimpleDataset(Dataset):
    def __init__(self, root):
        self.samples = []
        self.root = Path(root)
        # Ensure consistent class order
        self.classes = sorted([d.name for d in self.root.iterdir() if d.is_dir()])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        
        print(f"Scanning {self.root}...")
        for c in self.classes:
            class_dir = self.root / c
            files = list(class_dir.glob("*.npy"))
            print(f"  {c}: {len(files)} files")
            for p in files:
                self.samples.append((p, self.class_to_idx[c]))
                
    def __len__(self): return len(self.samples)
    
    def __getitem__(self, i):
        p, label = self.samples[i]
        t = torch.from_numpy(np.load(p)).float().div(255.0)
        if len(t.shape)==2: t = t.unsqueeze(0)
        return t.repeat(3,1,1), label

def main():
    print(f"Optimizing Threshold for Checkpoint: {CHECKPOINT_PATH}")
    
    # 1. Load Dataset
    ds = SimpleDataset(DATA_DIR)
    if len(ds) == 0:
        print("[Error] Dataset empty.")
        return
        
    print(f"Classes: {ds.classes}")
    
    # 2. Initialize Architecture (Empty)
    print(f"Initializing {BASE_MODEL_NAME} architecture...")
    model = CvtForImageClassification.from_pretrained(
        BASE_MODEL_NAME,
        num_labels=len(ds.classes),
        ignore_mismatched_sizes=True
    )
    
    # 3. Load Weights Manually
    print("Loading trained weights...")
    try:
        state_dict = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        model.load_state_dict(state_dict)
    except Exception as e:
        print(f"[Critical Error] Failed to load weights: {e}")
        return

    model.to(DEVICE)
    model.eval()
    
    # 4. Run Inference
    norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    dl = DataLoader(ds, batch_size=32, shuffle=False)
    
    all_probs = []
    all_labels = []
    
    print("Running inference...")
    with torch.no_grad():
        for x, y in dl:
            x = norm(x.to(DEVICE))
            logits = model(pixel_values=x).logits
            probs = torch.softmax(logits, dim=1)[:, 1] # Probability of Class 1 (Malware)
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(y.numpy())
            
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    # 5. Find Best Threshold
    thresholds = np.arange(0.0, 1.0, 0.01)
    best_acc = 0.0
    best_thresh = 0.5
    
    print("\nScanning thresholds...")
    for t in thresholds:
        # If prob >= t, predict 1 (Malware), else 0 (Goodware)
        preds = (all_probs >= t).astype(int)
        acc = accuracy_score(all_labels, preds)
        
        if acc > best_acc:
            best_acc = acc
            best_thresh = t
            
    print("\n" + "="*40)
    print(f"OPTIMAL THRESHOLD : {best_thresh:.2f}")
    print(f"MAX ACCURACY      : {best_acc*100:.2f}%")
    print("="*40)
    
    # Show Breakdown at Best Threshold
    final_preds = (all_probs >= best_thresh).astype(int)
    cm = confusion_matrix(all_labels, final_preds)
    tn, fp, fn, tp = cm.ravel()
    
    print("\nConfusion Matrix (at Optimal Threshold):")
    print(f"TN (Goodware Correct): {tn}")
    print(f"FP (Good -> Mal)     : {fp}")
    print(f"FN (Mal -> Good)     : {fn}")
    print(f"TP (Malware Correct) : {tp}")

if __name__ == "__main__":
    main()