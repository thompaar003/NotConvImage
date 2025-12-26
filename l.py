import os
import math
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
import multiprocessing

# --- Config ---
BASE_DIR = Path("data_filtered/32bit")
SETS = ["train", "val","challenge"]
CLASSES = ["goodware", "malware","goodware_augmented"]

# --- Memory Safety Config ---
CHUNK_SIZE = 4 * 1024 * 1024  # Read 4MB at a time
MAX_WORKERS = 4               # Cap workers to prevent CPU/RAM saturation

def calculate_entropy_safe(file_path):
    """
    Calculates Shannon Entropy using streaming to prevent OOM.
    Memory Usage: Constant (~4MB), regardless of file size.
    """
    counts = np.zeros(256, dtype=np.int64)
    total_len = 0
    
    try:
        with open(file_path, 'rb') as f:
            while True:
                chunk = f.read(CHUNK_SIZE)
                if not chunk:
                    break
                # Efficiently count bytes in this chunk
                counts += np.bincount(np.frombuffer(chunk, dtype=np.uint8), minlength=256)
                total_len += len(chunk)
        
        if total_len == 0: 
            return 0.0
            
        # Calculate probabilities once at the end
        probs = counts / total_len
        probs = probs[probs > 0] # Filter zero-probabilities for log
        
        return -np.sum(probs * np.log2(probs))
        
    except Exception:
        return 0.0

def analyze_file(args):
    path, label, split = args
    try:
        # get size without reading file
        size_mb = path.stat().st_size / (1024 * 1024)
        entropy = calculate_entropy_safe(path)
        return (split, label, size_mb, entropy)
    except:
        return None

def main():
    print("[DeepBinary] Starting Distribution Analysis (Memory Safe Mode)...")
    print(f"Target: {BASE_DIR}")
    
    tasks = []
    for split in SETS:
        for label in CLASSES:
            target_dir = BASE_DIR / split / label
            if not target_dir.exists():
                print(f"[Warn] Directory not found: {target_dir}")
                continue
                
            print(f"Indexing {split}/{label}...")
            for p in target_dir.rglob("*"):
                if p.is_file():
                    tasks.append((p, label, split))

    print(f"Analyzing {len(tasks)} files using {MAX_WORKERS} workers...")

    # Multiprocessing with capped workers
    with multiprocessing.Pool(MAX_WORKERS) as pool:
        # Use imap_unordered for slightly better performance
        results = list(tqdm(pool.imap(analyze_file, tasks), total=len(tasks)))

    # Aggregation
    data = {s: {c: {'size': [], 'entropy': []} for c in CLASSES} for s in SETS}
    
    for res in results:
        if res is None: continue
        split, label, size, entropy = res
        data[split][label]['size'].append(size)
        data[split][label]['entropy'].append(entropy)

    # Report Generation
    print("\n" + "="*60)
    print(f"{'DATASET':<15} | {'CLASS':<10} | {'COUNT':<6} | {'MEDIAN SIZE':<12} | {'AVG ENTROPY':<12}")
    print("-" * 60)
    
    stats = {} 
    
    for split in SETS:
        for label in CLASSES:
            sizes = np.array(data[split][label]['size'])
            ents = np.array(data[split][label]['entropy'])
            
            if len(sizes) == 0: continue
            
            count = len(sizes)
            med_size = np.median(sizes)
            mean_ent = np.mean(ents)
            p90_size = np.percentile(sizes, 90)
            
            stats[f"{split}_{label}"] = (med_size, mean_ent)
            
            print(f"{split:<15} | {label:<10} | {count:<6} | {med_size:<5.2f} MB      | {mean_ent:<5.3f}")
            print(f"{'':<15} | {'(p90)':<10} | {'':<6} | {p90_size:<5.2f} MB      | {'-':<5}")
            print("-" * 60)

if __name__ == "__main__":
    main()