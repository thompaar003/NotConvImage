import os
import shutil
import numpy as np
import pefile
import multiprocessing
from pathlib import Path
from tqdm import tqdm

# --- Configuration ---
# PATH TO YOUR NEW BENIGN SAMPLES
EXTERNAL_SOURCE_DIR = Path("data/collectedgoodware") 

# TARGET: The filtered dataset we created in Step 9
TARGET_TRAIN_DIR = Path("data_filtered/32bit/train/goodware")

# --- Criteria ---
MIN_SIZE_MB = 2.0
MIN_ENTROPY = 7.1
TARGET_MACHINE = 0x014c # 32-bit Machine Code

# --- Memory Safety Settings ---
MAX_WORKERS = 4      # Keep this low (2-4) to prevent OOM
CHUNK_SIZE = 4 * 1024 * 1024 # Read files in 4MB chunks

def calculate_entropy_stream(file_path):
    """
    Calculates Shannon Entropy using streaming to prevent OOM on large files.
    """
    counts = np.zeros(256, dtype=np.int64)
    total_len = 0
    
    try:
        with open(file_path, 'rb') as f:
            while True:
                chunk = f.read(CHUNK_SIZE)
                if not chunk:
                    break
                # tally counts for this chunk
                counts += np.bincount(np.frombuffer(chunk, dtype=np.uint8), minlength=256)
                total_len += len(chunk)
                
        if total_len == 0: 
            return 0.0
            
        probs = counts / total_len
        probs = probs[probs > 0]
        return -np.sum(probs * np.log2(probs))
        
    except Exception:
        return 0.0

def is_32bit(file_path):
    try:
        # fast_load=True avoids parsing all data directories
        pe = pefile.PE(file_path, fast_load=True)
        is_32 = (pe.FILE_HEADER.Machine == TARGET_MACHINE)
        pe.close()
        return is_32
    except:
        return False

def analyze_and_inject(file_path):
    try:
        # 1. Size Check (Fastest - requires no read)
        size_bytes = file_path.stat().st_size
        size_mb = size_bytes / (1024 * 1024)
        
        # 2. Entropy Check (Streamed)
        # Only calculate if we need to verify the "Challenge Profile"
        # If size is already > 2MB, it qualifies as Hard Negative regardless of entropy?
        # Let's stick to strict OR criteria, but calculate carefully.
        
        entropy = calculate_entropy_stream(file_path)
        
        # Criteria: Is it a "Hard Negative"?
        is_hard_negative = (size_mb > MIN_SIZE_MB) or (entropy > MIN_ENTROPY)
        
        if not is_hard_negative:
            return "ignored_too_easy"

        # 3. Architecture Check
        if not is_32bit(file_path):
            return "ignored_wrong_arch"

        # 4. Inject
        # Use a unique name to prevent overwrites
        # Use the file size as part of name to help debug later
        safe_name = f"ext_{int(size_mb)}MB_{file_path.name}"
        dest_path = TARGET_TRAIN_DIR / safe_name
        
        # Copying large files is I/O bound, not CPU bound
        shutil.copy2(file_path, dest_path)
        return "injected"
        
    except Exception:
        return "error"

def main():
    print(f"[DeepBinary] External Injection Protocol (Safe Mode)")
    print(f"   Source: {EXTERNAL_SOURCE_DIR}")
    print(f"   Target: {TARGET_TRAIN_DIR}")
    print(f"   Workers: {MAX_WORKERS} (Capped for RAM safety)")
    
    if not EXTERNAL_SOURCE_DIR.exists():
        print(f"Error: Source directory {EXTERNAL_SOURCE_DIR} not found.")
        return
    
    if not TARGET_TRAIN_DIR.exists():
        print(f"Error: Target directory {TARGET_TRAIN_DIR} not found.")
        print("Run 9_create_filtered_dataset.py first!")
        return

    # Collect files
    tasks = [p for p in EXTERNAL_SOURCE_DIR.rglob("*") if p.is_file()]
    print(f"Scanning {len(tasks)} external files...")
    
    # Use safe number of workers
    with multiprocessing.Pool(MAX_WORKERS) as pool:
        results = list(tqdm(pool.imap_unordered(analyze_and_inject, tasks), total=len(tasks)))
        
    stats = {k: results.count(k) for k in set(results)}
    
    print("\n" + "="*40)
    print("       INJECTION REPORT       ")
    print("="*40)
    print(f"Successfully Injected : {stats.get('injected', 0)}")
    print(f"Ignored (Too Easy)    : {stats.get('ignored_too_easy', 0)}")
    print(f"Ignored (Wrong Arch)  : {stats.get('ignored_wrong_arch', 0)}")
    print(f"Errors                : {stats.get('error', 0)}")
    print("="*40)
    
    if stats.get('injected', 0) > 0:
        print("\n[SUCCESS] Hard negatives added.")
        print("Next Step: Re-run '2_image_converter.py' on 'data_filtered'.")

if __name__ == "__main__":
    main()