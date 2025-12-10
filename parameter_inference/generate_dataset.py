"""
Main script for generating gravitational wave datasets.
Uses the functions from noise_data_gen_v2.py with configuration management.
"""

import argparse
import os
from data_generation_config import DataGenConfig, get_default_ligo_config, get_default_et_config
from noise_data_gen_v2 import generate_target_snr_dataset


def main():
    parser = argparse.ArgumentParser(description='Generate GW datasets with configuration')
    parser.add_argument('--config', type=str, help='Path to configuration JSON file')
    parser.add_argument('--detector', choices=['LIGO', 'ET'], help='Override detector type')
    parser.add_argument('--snr', type=float, help='Override target SNR')
    parser.add_argument('--output', type=str, help='Override output directory')
    
    args = parser.parse_args()
    
    # Load configuration
    if args.config:
        if os.path.exists(args.config):
            print(f"Loading configuration from: {args.config}")
            config = DataGenConfig.load_json(args.config)
        else:
            print(f"Config file not found: {args.config}")
            return
    else:
        print("Using default LIGO configuration")
        config = get_default_ligo_config()
    
    # Override with command line arguments
    if args.detector:
        config.detector_type = args.detector
    if args.snr:
        config.target_snr = args.snr
    if args.output:
        config.output_dir = args.output
    
    # Generate parameter ranges
    m1_range = config.get_m1_range()
    m2_range = config.get_m2_range() 
    spin_range = config.get_spin_range()
    
    print(f"Configuration:")
    print(f"  Detector: {config.detector_type}")
    print(f"  Target SNR: {config.target_snr}")
    print(f"  Mass1 range: {config.m1_min}-{config.m1_max} ({config.m1_samples} samples)")
    print(f"  Mass2 range: {config.m2_min}-{config.m2_max} ({config.m2_samples} samples)")
    print(f"  Spin range: {config.spin_min}-{config.spin_max} ({config.spin_samples} samples)")
    print(f"  Output directory: {config.output_dir}")
    print()
    
    # Save configuration used
    os.makedirs(config.output_dir, exist_ok=True)
    config_save_path = os.path.join(config.output_dir, "generation_config.json")
    config.save_json(config_save_path)
    print(f"Saved configuration to: {config_save_path}")
    
    # Generate dataset
    results = generate_target_snr_dataset(
        m1_range=m1_range,
        m2_range=m2_range,
        spin_range=spin_range,
        target_snr_value=config.target_snr,
        initial_distance_guess=config.initial_distance_mpc,
        f_cutoff=config.f_cutoff_hz,
        sampling_rate=config.sampling_rate_hz,
        sensitivity_file=config.sensitivity_file,
        approximant=config.approximant,
        random_seed_base=config.random_seed_base,
        output_dir=config.output_dir,
        verbose_waveform=False,
        detector_type=config.detector_type
    )
    
    print(f"\nDataset generation completed!")
    print(f"Results saved in: {config.output_dir}")


if __name__ == "__main__":
    main()