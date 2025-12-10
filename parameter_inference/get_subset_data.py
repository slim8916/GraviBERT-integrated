import h5py
import numpy as np
import os
import argparse
from typing import List

def create_training_subsets(
    source_train_path: str, 
    output_dir: str, 
    subset_sizes: List[int], 
    seed: int = 42
):
    """
    Creates smaller, random training subsets from a larger training HDF5 file.

    Args:
        source_train_path (str): Path to the source training H5 file 
                                 (e.g., 'train.h5' from the 80-10-10 split).
        output_dir (str): Directory where the subset files will be saved.
        subset_sizes (List[int]): A list of integer sizes for the desired subsets. Like 20000, 30000, 40000 ...
        seed (int): Random seed for reproducibility of the sampling.
    """
    if not os.path.exists(source_train_path):
        print(f"Error: Source training file not found at {source_train_path}")
        return

    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory for subsets: {output_dir}")

    print(f"Reading all keys from source file: {source_train_path}")
    with h5py.File(source_train_path, 'r') as f_in:
        all_keys = list(f_in.keys())
    
    if not all_keys:
        print("Error: No data found in the source HDF5 file.")
        return

    total_samples = len(all_keys)
    print(f"Found {total_samples} total samples in the source training file.")

    rng = np.random.default_rng(seed)
    rng.shuffle(all_keys)
    
    for size in sorted(subset_sizes):
        if size > total_samples:
            print(f"Warning: Subset size {size} is larger than the available {total_samples} samples. Skipping.")
            continue

        subset_keys = all_keys[:size]
        
        output_filename = f'train_{size}.h5'
        output_path = os.path.join(output_dir, output_filename)
        
        print(f"\nCreating subset of size {size}. Writing to {output_path}...")
        
        with h5py.File(source_train_path, 'r') as f_in, h5py.File(output_path, 'w') as f_out:
            for i, key in enumerate(subset_keys):
                if (i + 1) % 10000 == 0:
                    print(f"  ...copied {i+1}/{size} samples...")
                if key in f_in:
                    f_in.copy(key, f_out)
        print(f"Finished writing subset of size {size}.")

    print("\nSubset creation process finished successfully!")


if __name__ == '__main__':
  
    parser = argparse.ArgumentParser(
        description="Create smaller training subsets from a large H5 training file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        '--source_file', 
        type=str, 
        required=True, 
        help="Path to the large source training H5 file (e.g., train.h5)."
    )
    parser.add_argument(
        '--output_dir', 
        type=str, 
        required=True, 
        help="Directory to save the new subset H5 files."
    )
    parser.add_argument(
        '--sizes',
        nargs='+',  # This allows for multiple values
        type=int,
        required=True,
        help="A list of desired subset sizes (e.g., 20000 50000)."
    )
    parser.add_argument(
        '--seed', 
        type=int, 
        default=42, 
        help="Random seed for reproducible sampling."
    )
    
    args = parser.parse_args()
    
    create_training_subsets(
        source_train_path=args.source_file, 
        output_dir=args.output_dir, 
        subset_sizes=args.sizes,
        seed=args.seed
    )

    # python get_subset_data.py --source_file /path/to/your/train.h5 --output_dir /path/to/save/subsets/ --sizes 20000 50000
