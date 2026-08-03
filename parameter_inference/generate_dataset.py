"""
Main script for generating gravitational wave datasets.
Uses the functions from noise_data_gen_v2.py with configuration management.
"""

import argparse
import os
from data_generation_config import DataGenConfig, get_default_ligo_config, get_default_et_config
from noise_data_gen_v2 import generate_target_snr_dataset, generate_target_snr_dataset_parallel


def main():
    parser = argparse.ArgumentParser(description='Generate GW datasets with configuration')
    parser.add_argument('--config', type=str, help='Path to configuration JSON file')
    parser.add_argument('--detector', choices=['LIGO', 'ET'], help='Override detector type')
    parser.add_argument('--snr', type=float, help='Override target SNR')
    parser.add_argument('--output', type=str, help='Override output directory')
    parser.add_argument('--parallel', action='store_true', help='Use deterministic multiprocessing generation')
    parser.add_argument('--workers', type=int, help='Number of worker processes for parallel generation')
    parser.add_argument('--shard-size', type=int, help='Number of attempted samples per parallel shard')
    parser.add_argument('--batch-size', type=int, help='Number of generated samples saved per HDF5 write')
    parser.add_argument('--keep-shards', action='store_true', help='Keep intermediate per-shard HDF5/CSV files')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite generated metadata/HDF5/shard outputs if present')
    parser.add_argument(
        '--buggy-noise',
        action='store_true',
        help='Reproduce original GraviBERT noise bugs. Default is fixed exact-length PSD noise generation.'
    )
    parser.add_argument(
        '--allow-skips',
        action='store_true',
        help='Allow waveform-generation skips. By default, parallel generation aborts on skips to avoid silent seed divergence from the original sequential code.'
    )
    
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
    if args.parallel:
        config.parallel = True
    if args.workers is not None:
        config.num_workers = args.workers
    if args.shard_size is not None:
        config.shard_size = args.shard_size
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.keep_shards:
        config.keep_shards = True
    if args.overwrite:
        config.overwrite_output = True
    if args.allow_skips:
        config.allow_skips = True
    if args.buggy_noise:
        config.use_buggy_noise = True
    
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
    print(f"  Parallel: {config.parallel}")
    print(f"  Workers: {config.num_workers}")
    print(f"  Shard size: {config.shard_size}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Allow skips: {config.allow_skips}")
    print(f"  Buggy noise compatibility mode: {config.use_buggy_noise}")
    print()
    
    # Save configuration used
    os.makedirs(config.output_dir, exist_ok=True)
    config_save_path = os.path.join(config.output_dir, "generation_config.json")
    config.save_json(config_save_path)
    print(f"Saved configuration to: {config_save_path}")
    
    common_kwargs = dict(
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
        detector_type=config.detector_type,
        batch_size=config.batch_size,
        use_buggy_noise=config.use_buggy_noise,
    )

    # Generate dataset. Default behavior remains sequential unless parallel is requested.
    if config.parallel or config.num_workers > 1:
        results = generate_target_snr_dataset_parallel(
            **common_kwargs,
            num_workers=config.num_workers,
            shard_size=config.shard_size,
            keep_shards=config.keep_shards,
            overwrite_output=config.overwrite_output,
            allow_skips=config.allow_skips,
        )
    else:
        results = generate_target_snr_dataset(**common_kwargs)
    
    print(f"\nDataset generation completed!")
    print(f"Results saved in: {config.output_dir}")


if __name__ == "__main__":
    main()
