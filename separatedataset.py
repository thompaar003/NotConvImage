import os
import shutil
import pefile
import multiprocessing
from pathlib import Path
from tqdm import tqdm
import functools

# --- Configuration ---
INPUT_DIRS = [
    Path("data/RawPEs"),         # Contains train/ and val/
    Path("data/challengetest")   # Contains challenge files
]

OUTPUT_ROOT = Path("data_separated")

# PE Machine Constants
IMAGE_FILE_MACHINE_I386 = 0x014c   # 32-bit
IMAGE_FILE_MACHINE_AMD64 = 0x8664  # 64-bit

def get_architecture_type(file_path):
    """
    Analyzes a PE file to determine if it is .NET, 32-bit Native, or 64-bit Native.
    Priority: .NET > Native.
    """
    try:
        pe = pefile.PE(file_path, fast_load=True)
        
        # 1. Check for .NET (CLR Header)
        # The COM Descriptor Directory is index 14 in the Data Directory.
        # If VirtualAddress is > 0, it contains a CLR header.
        if (hasattr(pe, 'OPTIONAL_HEADER') and 
            len(pe.OPTIONAL_HEADER.DATA_DIRECTORY) > 14 and 
            pe.OPTIONAL_HEADER.DATA_DIRECTORY[14].VirtualAddress != 0):
            pe.close()
            return "dotnet"

        # 2. Check Machine Architecture (if not .NET)
        machine = pe.FILE_HEADER.Machine
        pe.close()
        
        if machine == IMAGE_FILE_MACHINE_I386:
            return "32bit"
        elif machine == IMAGE_FILE_MACHINE_AMD64:
            return "64bit"
        else:
            return "unknown_arch"
            
    except pefile.PEFormatError:
        return "not_pe"
    except Exception as e:
        return "error"

def process_file(file_info):
    """
    Worker function to process a single file.
    file_info is a tuple: (full_path, relative_path_from_source_root)
    """
    src_path, relative_path = file_info
    
    arch_type = get_architecture_type(src_path)
    
    if arch_type in ["32bit", "64bit", "dotnet"]:
        # Construct new path: data_separated/{arch}/{original_structure}
        # Example: data_separated/32bit/train/goodware/file.exe
        dest_path = OUTPUT_ROOT / arch_type / relative_path
        
        try:
            os.makedirs(dest_path.parent, exist_ok=True)
            shutil.copy2(src_path, dest_path)
            return arch_type
        except Exception as e:
            return f"copy_error: {e}"
    
    return arch_type

def main():
    print(f"[DeepBinary] Initializing Separation Protocol...")
    print(f"[DeepBinary] Input Sources: {[str(p) for p in INPUT_DIRS]}")
    print(f"[DeepBinary] Output Target: {OUTPUT_ROOT}")
    
    # 1. Collect all files to process
    files_to_process = []
    
    for root_dir in INPUT_DIRS:
        if not root_dir.exists():
            print(f"[Warning] Directory not found: {root_dir}")
            continue
            
        # We walk the tree. 
        # If root_dir is 'data/RawPEs', and we find 'data/RawPEs/train/goodware/x.exe',
        # relative_path becomes 'train/goodware/x.exe'
        print(f"scanning {root_dir}...")
        for path in root_dir.rglob("*"):
            if path.is_file():
                # Skip .DS_Store or non-binary junk if necessary, though PE check handles it
                rel_path = path.relative_to(root_dir)
                files_to_process.append((path, rel_path))

    print(f"[DeepBinary] Found {len(files_to_process)} files. Starting multiprocessing pool...")

    # 2. Setup Multiprocessing
    # Using roughly CPU count - 1 to keep system responsive, or just CPU count.
    num_workers = max(1, multiprocessing.cpu_count())
    
    stats = {
        "32bit": 0,
        "64bit": 0,
        "dotnet": 0,
        "not_pe": 0,
        "unknown_arch": 0,
        "error": 0
    }

    with multiprocessing.Pool(processes=num_workers) as pool:
        # imap_unordered is generally faster for this as order doesn't matter
        results = list(tqdm(
            pool.imap_unordered(process_file, files_to_process), 
            total=len(files_to_process),
            unit="file"
        ))

    # 3. Aggregate Stats
    for res in results:
        if res.startswith("copy_error"):
            stats["error"] += 1
        else:
            stats[res] = stats.get(res, 0) + 1

    # 4. Report
    print("\n" + "="*40)
    print("       DATASET SEPARATION REPORT       ")
    print("="*40)
    print(f"Native 32-bit PEs : {stats['32bit']}")
    print(f"Native 64-bit PEs : {stats['64bit']}")
    print(f".NET Assemblies   : {stats['dotnet']}")
    print("-" * 40)
    print(f"Ignored (Not PE)  : {stats['not_pe']}")
    print(f"Ignored (Unknown) : {stats['unknown_arch']}")
    print(f"Errors            : {stats['error']}")
    print("="*40)
    print(f"[DeepBinary] Process Complete. Data is ready in '{OUTPUT_ROOT}'.")

if __name__ == '__main__':
    main()