# Data Generation Configuration Files

This directory contains configuration files for gravitational wave data generation.

## Available Configurations

### `ligo_default.json`
Standard configuration for LIGO detector data generation with SNR=30.

### `et_default.json` 
Standard configuration for Einstein Telescope data generation with SNR=50.

## Usage

### Generate with default LIGO config:
```bash
python generate_dataset.py --config data_configs/ligo_default.json
```

### Generate with ET config:
```bash
python generate_dataset.py --config data_configs/et_default.json
```

### Override parameters:
```bash
# Override SNR
python generate_dataset.py --config data_configs/ligo_default.json --snr 15

# Override detector type
python generate_dataset.py --detector ET --snr 50

# Override output directory
python generate_dataset.py --config data_configs/ligo_default.json --output my_custom_dataset
```

### Generate in parallel:
```bash
python generate_dataset.py \
  --config data_configs/ligo_default.json \
  --parallel \
  --workers 8 \
  --shard-size 250 \
  --batch-size 1000
```

### Reproduce the original noise-generation bugs:
```bash
python generate_dataset.py \
  --config data_configs/ligo_default.json \
  --buggy-noise
```

By default, `use_buggy_noise` is `false`, so generated data uses the fixed
exact-length PSD noise path.

### Use default settings (no config file):
```bash
python generate_dataset.py
```

## Configuration Parameters

- `m1_min/max, m1_samples`: Primary mass range and number of samples
- `m2_min/max, m2_samples`: Secondary mass range and number of samples  
- `spin_min/max, spin_samples`: Spin range and number of samples
- `target_snr`: Target signal-to-noise ratio
- `detector_type`: "LIGO" or "ET"
- `sensitivity_file`: PSD file for ET detector
- `output_dir`: Directory to save generated dataset
- `random_seed_base`: Base seed for reproducible generation
- `parallel`: Enable deterministic multiprocessing generation
- `num_workers`: Number of parallel worker processes
- `shard_size`: Number of attempted parameter combinations per worker shard
- `batch_size`: Number of generated waveforms per HDF5 write
- `use_buggy_noise`: If true, reproduce the original PyCBC length/ET fallback bugs

## Output Structure

Generated datasets are saved with this structure:
```
output_dir/
├── generation_config.json  # Configuration used
├── metadata.csv            # Parameter values for each waveform
└── waveforms.h5           # Time series data
```
