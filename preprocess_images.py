import os
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import math
import multiprocessing
import sys

# --- Configuration ---
INPUT_ROOT = Path("data_filtered")
OUTPUT_ROOT = Path("data_processed_filtered")

# EfficientNet Standard
TARGET_SIZE = (512, 512) 

# Threshold to switch to Memory Mapping (100 MB)
MEMMAP_THRESHOLD = 100 * 1024 * 1024 

# Disable PIL's limit on huge images (necessary for large binaries)
Image.MAX_IMAGE_PIXELS = None 

# STAMINA Paper Width Table
def get_width(file_size_kb):
    if file_size_kb < 10: return 32
    if file_size_kb < 30: return 64
    if file_size_kb < 60: return 128
    if file_size_kb < 100: return 256
    if file_size_kb < 200: return 384
    if file_size_kb < 1000: return 512
    if file_size_kb < 1500: return 1024
    return 2048

def process_file(file_info):
    src_path, dest_path = file_info
    
    try:
        file_stat = os.stat(src_path)
        file_size = file_stat.st_size
        
        if file_size == 0:
            return "empty"

        # 1. Determine Dimensions
        file_size_kb = file_size / 1024
        width = get_width(file_size_kb)
        
        # Calculate height that fits perfectly (dropping trailing bytes to avoid copy)
        height = file_size // width
        
        # If the file is tiny (smaller than 1 row width), pad it in RAM
        if height == 0:
            with open(src_path, 'rb') as f:
                data = np.frombuffer(f.read(), dtype=np.uint8)
            pad_len = width - len(data)
            data = np.pad(data, (0, pad_len), 'constant')
            height = 1
            img_array = data.reshape((1, width))
        
        # 2. OOM SAFETY: Memory Map large files
        elif file_size > MEMMAP_THRESHOLD:
            # Calculate exact bytes to read (trim tail) to avoid np.pad copy
            readable_size = height * width
            
            # Create a read-only memory map (backed by disk, not RAM)
            # This effectively lets us open 1GB+ files with <1MB RAM usage
            img_array = np.memmap(src_path, dtype=np.uint8, mode='r', shape=(height, width))
            
        # 3. Standard Read for small files (faster for small I/O)
        else:
            # Truncate to fit width exactly to avoid padding copies
            readable_size = height * width
            with open(src_path, 'rb') as f:
                # Read only the bytes that fit
                data = np.frombuffer(f.read(readable_size), dtype=np.uint8)
            img_array = data.reshape((height, width))

        # 4. Convert to Image
        # Image.fromarray shares memory for read-only arrays where possible
        img = Image.fromarray(img_array, 'L')
        
        # 5. Resize
        # Resizing is the heavy CPU operation, but output is tiny (224x224)
        img = img.resize(TARGET_SIZE, Image.BILINEAR)
        
        # 6. Save
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(dest_path)
        
        # Explicit cleanup for memmap
        if isinstance(img_array, np.memmap):
            del img_array
            
        return "success"
        
    except Exception as e:
        return f"error: {e}"

def main():
    print(f"[ImageGen] Scanning source directory: {INPUT_ROOT}")
    print(f"[Config] Target Resolution: {TARGET_SIZE}")
    print(f"[Safety] Large File Memmap Threshold: {MEMMAP_THRESHOLD / 1024 / 1024} MB")
    
    files = list(INPUT_ROOT.rglob("*"))
    files = [f for f in files if f.is_file()]
    
    if not files:
        print("[Error] No files found.")
        return

    tasks = []
    for src_path in files:
        rel_path = src_path.relative_to(INPUT_ROOT)
        # Append .png to avoid collisions
        dest_path = OUTPUT_ROOT / Path(str(rel_path) + ".png")
        tasks.append((src_path, dest_path))
        
    # Use slightly fewer workers than cores to prevent IO thrashing on large files
    num_workers = max(1, multiprocessing.cpu_count() - 2)
    print(f"[ImageGen] Starting pool with {num_workers} workers on {len(tasks)} files...")
    
    stats = {"success": 0, "empty": 0, "error": 0}
    
    with multiprocessing.Pool(processes=num_workers) as pool:
        for result in tqdm(pool.imap_unordered(process_file, tasks, chunksize=50), total=len(tasks)):
            if result.startswith("error"):
                stats["error"] += 1
            else:
                stats[result] += 1

    print("\n" + "="*30)
    print("     CONVERSION REPORT")
    print("="*30)
    print(f"Successfully Converted : {stats['success']}")
    print(f"Skipped (Empty Files)   : {stats['empty']}")
    print(f"Errors                  : {stats['error']}")
    print("="*30)
    print(f"Images are saved to {OUTPUT_ROOT}")

if __name__ == "__main__":
    multiprocessing.freeze_support() 
    main()