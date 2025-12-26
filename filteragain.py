import os
import shutil
import numpy as np
import multiprocessing
from pathlib import Path
from tqdm import tqdm

# --- Configuration ---
SOURCE_ROOT = Path("data_separated/32bit") 
OUTPUT_ROOT = Path("data_filtered/32bit")

# --- REFINED THRESHOLDS (V2) ---
# Goodware Target: Strict Size Focus to boost Median from 0.16 -> ~5.0+
# We assume that if a file is > 1.0 MB, it's likely complex enough.
GW_STRICT_MIN_SIZE = 0.7  # Drop everything smaller than 1MB

# Malware Target: Relaxed to allow standard malware (Ent ~6.5)
MW_MAX_SIZE_MB = 4.0      # Allow up to 4MB (Challenge P90 is 3.03MB)
MW_MAX_ENTROPY = 7.6      # Allow up to 7.6 (Challenge avg is 6.5)

# --- Memory Safe Entropy ---
def calculate_entropy_safe(file_path):
    counts = np.zeros(256, dtype=np.int64)
    total_len = 0
    try:
        with open(file_path, 'rb') as f:
            while True:
                chunk = f.read(4*1024*1024)
                if not chunk: break
                counts += np.bincount(np.frombuffer(chunk, dtype=np.uint8), minlength=256)
                total_len += len(chunk)
        if total_len == 0: return 0.0
        probs = counts / total_len
        probs = probs[probs > 0]
        return -np.sum(probs * np.log2(probs))
    except:
        return 0.0

def filter_file(args):
    src_path, relative_path, label = args
    
    try:
        size_mb = src_path.stat().st_size / (1024 * 1024)
        
        keep = False
        reason = "dropped"

        if label == "goodware":
            # V2 LOGIC: STRICT SIZE
            # We drop the "OR Entropy" check because it admitted tiny files.
            if size_mb > GW_STRICT_MIN_SIZE:
                keep = True
                reason = "kept_big_goodware"
                
        elif label == "malware":
            # V2 LOGIC: RELAXED PROFILE
            # We calculate entropy only if size passes, to save CPU
            if size_mb < MW_MAX_SIZE_MB:
                entropy = calculate_entropy_safe(src_path)
                if entropy < MW_MAX_ENTROPY:
                    keep = True
                    reason = "kept_standard_malware"

        if keep:
            dest_path = OUTPUT_ROOT / relative_path
            os.makedirs(dest_path.parent, exist_ok=True)
            shutil.copy2(src_path, dest_path)
            return (reason, label)
            
    except Exception:
        return ("error", label)
    
    return ("dropped", label)

def main():
    print(f"[DeepBinary] Creating Filtered Dataset V2 (Strict Matching)...")
    print(f"   Goodware Criteria : Size > {GW_STRICT_MIN_SIZE}MB")
    print(f"   Malware Criteria  : Size < {MW_MAX_SIZE_MB}MB AND Ent < {MW_MAX_ENTROPY}")
    
    if OUTPUT_ROOT.exists():
        print(f"Cleaning previous output: {OUTPUT_ROOT}")
        shutil.rmtree(OUTPUT_ROOT)
        
    tasks = []
    # Walk existing structure
    for split in ["train", "val"]:
        for label in ["goodware", "malware"]:
            current_dir = SOURCE_ROOT / split / label
            if not current_dir.exists(): continue
                
            for p in current_dir.rglob("*"):
                if p.is_file():
                    rel_path = p.relative_to(SOURCE_ROOT)
                    tasks.append((p, rel_path, label))

    print(f"Scanning {len(tasks)} files...")
    
    num_workers = max(1, multiprocessing.cpu_count() // 2)
    with multiprocessing.Pool(num_workers) as pool:
        results = list(tqdm(pool.imap_unordered(filter_file, tasks), total=len(tasks)))
        
    stats = {"goodware": 0, "malware": 0}
    for res, label in results:
        if res.startswith("kept"):
            stats[label] += 1

    print("\n" + "="*50)
    print("       FILTERING V2 REPORT       ")
    print("="*50)
    print(f"Goodware Kept: {stats['goodware']}")
    print(f"Malware Kept : {stats['malware']}")
    print("="*50)
    
    if stats['goodware'] < 1000:
        print("[WARNING] Goodware count is low. You might need to inject more external big files.")
    else:
        print("[SUCCESS] Sufficient data volume retained.")

if __name__ == "__main__":
    main()