import pefile
import os
from pathlib import Path
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

# Configuration
TARGET_DIR = "data/data_separated/32bit/test"

def check_dotnet(file_path):
    try:
        pe = pefile.PE(file_path, fast_load=True)
        
        # Check for COM Descriptor (The .NET Directory)
        # Index 14 (0xE) in the Data Directory array
        com_dir = pe.OPTIONAL_HEADER.DATA_DIRECTORY[14]
        
        if com_dir.VirtualAddress != 0 and com_dir.Size > 0:
            return 'NET'
        else:
            return 'Native'
            
    except Exception:
        return 'Error'

def main():
    print(f"Scanning for .NET contamination in {TARGET_DIR}...")
    
    # Collect files
    files = []
    for root, _, filenames in os.walk(TARGET_DIR):
        for f in filenames:
            files.append(os.path.join(root, f))
            
    print(f"Found {len(files)} files. analyzing...")
    
    stats = {'NET': 0, 'Native': 0, 'Error': 0}
    
    # We need to track Benign vs Malware .NET rates specifically
    breakdown = {
        'train_good': {'NET': 0, 'Native': 0},
        'train_mal':  {'NET': 0, 'Native': 0},
        'test_good':  {'NET': 0, 'Native': 0},
        'test_mal':   {'NET': 0, 'Native': 0}
    }

    with Pool(max(1, cpu_count() - 2)) as p:
        for path, result in tqdm(zip(files, p.imap(check_dotnet, files, chunksize=100)), total=len(files)):
            stats[result] += 1
            
            # Update detailed breakdown
            path_lower = path.lower()
            is_train = 'train' in path_lower
            is_good = 'goodware' in path_lower
            
            key_split = 'train' if is_train else 'test'
            key_label = 'good' if is_good else 'mal'
            
            if result != 'Error':
                breakdown[f"{key_split}_{key_label}"][result] += 1

    print("\n--- .NET Contamination Report ---")
    print(f"Total Files: {len(files)}")
    print(f"Total .NET:  {stats['NET']} ({stats['NET']/len(files)*100:.1f}%)")
    print(f"Total Native: {stats['Native']}")
    print("\n--- Breakdown by Split ---")
    
    for group, data in breakdown.items():
        total = data['NET'] + data['Native']
        if total > 0:
            net_pct = (data['NET'] / total) * 100
            print(f"{group:<12} | Native: {data['Native']:<6} | .NET: {data['NET']:<6} ({net_pct:.1f}%)")

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()