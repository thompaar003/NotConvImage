import os
import shutil
import numpy as np
import multiprocessing
from pathlib import Path
from tqdm import tqdm

# --- Configuration ---
# Input: Your current separated dataset
SOURCE_ROOT = Path("data_separated/32bit") 
# Output: The new "Challenge-Aligned" dataset
OUTPUT_ROOT = Path("data_filtered/32bit")

# --- Filtering Thresholds (Derived from Step 7) ---
# Goodware Target: Match Challenge (Big/High Entropy)
GW_MIN_SIZE_MB = 2.0
GW_MIN_ENTROPY = 7.1

# Malware Target: Match Challenge (Small/Lower Entropy)
MW_MAX_SIZE_MB = 1.5
MW_MAX_ENTROPY = 7.0

def calculate_entropy(file_path):
    try:
        with open(file_path, 'rb') as f:
            data = f.read()
        if not data: return 0.0
        counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
        probs = counts / len(data)
        probs = probs[probs > 0]
        return -np.sum(probs * np.log2(probs))
    except:
        return 0.0

def filter_file(args):
    src_path, relative_path, label = args
    
    try:
        size_mb = src_path.stat().st_size / (1024 * 1024)
        entropy = calculate_entropy(src_path)
        
        keep = False
        reason = "dropped"

        if label == "goodware":
            # Logic: Keep if it looks like an Installer (Big OR Packed)
            if size_mb > GW_MIN_SIZE_MB or entropy > GW_MIN_ENTROPY:
                keep = True
                reason = "kept_hard_negative"
                
        elif label == "malware":
            # Logic: Keep if it looks Stealthy (Small AND Unpacked)
            if size_mb < MW_MAX_SIZE_MB and entropy < MW_MAX_ENTROPY:
                keep = True
                reason = "kept_stealth_malware"

        if keep:
            # MIRROR STRUCTURE: Keep exact same train/val split
            dest_path = OUTPUT_ROOT / relative_path
            os.makedirs(dest_path.parent, exist_ok=True)
            shutil.copy2(src_path, dest_path)
            return (reason, label)
            
    except Exception:
        return ("error", label)
    
    return ("dropped", label)

def main():
    print(f"[DeepBinary] Creating Filtered Dataset (In-Place Split Preservation)...")
    print(f"   Goodware Criteria : Size > {GW_MIN_SIZE_MB}MB OR Ent > {GW_MIN_ENTROPY}")
    print(f"   Malware Criteria  : Size < {MW_MAX_SIZE_MB}MB AND Ent < {MW_MAX_ENTROPY}")
    
    if OUTPUT_ROOT.exists():
        print(f"Cleaning previous output: {OUTPUT_ROOT}")
        shutil.rmtree(OUTPUT_ROOT)
        
    tasks = []
    
    # Walk the existing directory structure to preserve paths
    # We look at data_separated/32bit/train and data_separated/32bit/val
    for split in ["train", "val"]:
        for label in ["goodware", "malware"]:
            current_dir = SOURCE_ROOT / split / label
            if not current_dir.exists():
                continue
                
            for p in current_dir.rglob("*"):
                if p.is_file():
                    # Calculate relative path to preserve structure
                    # e.g. "train/goodware/folderA/file.exe"
                    rel_path = p.relative_to(SOURCE_ROOT)
                    tasks.append((p, rel_path, label))

    print(f"Scanning {len(tasks)} files...")
    
    num_workers = max(1, multiprocessing.cpu_count())
    with multiprocessing.Pool(num_workers) as pool:
        results = list(tqdm(pool.imap_unordered(filter_file, tasks), total=len(tasks)))
        
    # Stats
    stats = {
        "goodware": {"kept": 0, "total": 0},
        "malware": {"kept": 0, "total": 0}
    }
    
    for res, label in results:
        stats[label]["total"] += 1
        if res.startswith("kept"):
            stats[label]["kept"] += 1

    print("\n" + "="*50)
    print("       FILTERING REPORT       ")
    print("="*50)
    
    gw_kept = stats['goodware']['kept']
    gw_total = stats['goodware']['total']
    mw_kept = stats['malware']['kept']
    mw_total = stats['malware']['total']
    
    print(f"Goodware Kept: {gw_kept} / {gw_total} ({gw_kept/gw_total*100:.1f}%)")
    print(f"Malware Kept : {mw_kept} / {mw_total} ({mw_kept/mw_total*100:.1f}%)")
    print("-" * 50)
    print(f"New Dataset: {OUTPUT_ROOT}")
    print("="*50)
    
    if gw_kept < 500:
        print("\n[CRITICAL WARNING] Dataset is too small.")
        print("You do not have enough 'Challenge-Like' Goodware.")
        print("The model will overfit. You MUST download large external benign installers.")

if __name__ == "__main__":
    main()