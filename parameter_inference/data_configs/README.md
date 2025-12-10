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

## Output Structure

Generated datasets are saved with this structure:
```
output_dir/
├── generation_config.json  # Configuration used
├── metadata.csv            # Parameter values for each waveform
└── waveforms.h5           # Time series data
```