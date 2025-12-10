import h5py
import numpy as np
from sklearn.model_selection import train_test_split
import os
import argparse

def split_h5_dataset(input_path: str, output_dir: str, seed: int = 42):
    """
    Splits a large H5 dataset into training, validation, and test sets (80/10/10)
    and saves them as separate HDF5 files.

    Args:
        input_path (str): Path to the source H5 file.
        output_dir (str): Directory where the output files will be saved.
        seed (int): Random seed for reproducibility of the split.
    """
    if not os.path.exists(input_path):
        print(f"Error: Input file not found at {input_path}")
        return

    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")

    print(f"Reading keys from source file: {input_path}")
    with h5py.File(input_path, 'r') as f_in:
        keys = list(f_in.keys())
    
    if not keys:
        print("Error: No data found in the input HDF5 file.")
        return

    print(f"Found {len(keys)} total samples.")


    train_keys, val_test_keys = train_test_split(
        keys,
        test_size=0.2,
        random_state=seed,
        shuffle=True
    )

    val_keys, test_keys = train_test_split(
        val_test_keys,
        test_size=0.5,
        random_state=seed,
        shuffle=True
    )

    print("\nSplit summary:")
    print(f"Training set size: {len(train_keys)} samples ({len(train_keys)/len(keys):.0%})")
    print(f"Validation set size: {len(val_keys)} samples ({len(val_keys)/len(keys):.0%})")
    print(f"Test set size: {len(test_keys)} samples ({len(test_keys)/len(keys):.0%})")

    # --- Helper function to write a split to a new HDF5 file ---
    def write_split_to_h5(source_path: str, output_path: str, split_keys: list):
        print(f"\nWriting {len(split_keys)} samples to {output_path}...")
        with h5py.File(source_path, 'r') as f_in, h5py.File(output_path, 'w') as f_out:
            for key in split_keys:
                if key in f_in:
                    f_in.copy(key, f_out)
        print("Write complete.")

    write_split_to_h5(input_path, os.path.join(output_dir, 'train.h5'), train_keys)
    write_split_to_h5(input_path, os.path.join(output_dir, 'val.h5'), val_keys)
    write_split_to_h5(input_path, os.path.join(output_dir, 'test.h5'), test_keys)

    print("\nDataset splitting process finished successfully!")


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser(
        description="Split an H5 dataset into train, validation, and test sets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        '--input_file', 
        type=str, 
        required=True, 
        help="Path to the large source H5 file."
    )
    parser.add_argument(
        '--output_dir', 
        type=str, 
        required=True, 
        help="Directory to save the train.h5, val.h5, and test.h5 files."
    )
    parser.add_argument(
        '--seed', 
        type=int, 
        default=42, 
        help="Random seed for reproducible splits."
    )
    
    args = parser.parse_args()
    
    split_h5_dataset(
        input_path=args.input_file, 
        output_dir=args.output_dir, 
        seed=args.seed
    )

    # To run this script from your terminal:
    # python split_dataset.py --input_file /path/to/your/large_dataset.h5 --output_dir /path/to/save/splits/
