"""
Configuration system for gravitational wave data generation.
"""

from dataclasses import dataclass, fields
import json
import numpy as np


@dataclass
class DataGenConfig:
    """Configuration for data generation"""
    # Parameter ranges
    m1_min: float = 5.0
    m1_max: float = 150.0
    m1_samples: int = 30
    m2_min: float = 5.0
    m2_max: float = 150.0
    m2_samples: int = 30
    spin_min: float = -0.4
    spin_max: float = 0.4
    spin_samples: int = 15
    
    # Physics parameters
    target_snr: float = 30.0
    initial_distance_mpc: float = 500.0
    sampling_rate_hz: int = 4096
    f_cutoff_hz: float = 20.0
    
    # Generation settings
    detector_type: str = "LIGO"  # "LIGO" or "ET"
    sensitivity_file: str = "ETB_PSD.txt"
    approximant: str = "SEOBNRv4"  # Waveform approximant: "SEOBNRv4", "IMRPhenomD"
    random_seed_base: int = 2024
    output_dir: str = "generated_dataset"
    experiment_name: str = "gw_dataset"

    # Parallel generation settings. Defaults keep the original sequential behavior.
    parallel: bool = False
    num_workers: int = 1
    shard_size: int = 250
    batch_size: int = 1000
    keep_shards: bool = False
    overwrite_output: bool = False
    allow_skips: bool = False

    # Noise-generation compatibility mode. Default is fixed/noisefix behavior.
    # Set true only to reproduce the original GraviBERT PyCBC length/ET fallback bugs.
    use_buggy_noise: bool = False
    
    def get_m1_range(self):
        return np.unique(np.linspace(self.m1_min, self.m1_max, self.m1_samples))
    
    def get_m2_range(self):
        return np.unique(np.linspace(self.m2_min, self.m2_max, self.m2_samples))
    
    def get_spin_range(self):
        return np.unique(np.linspace(self.spin_min, self.spin_max, self.spin_samples))
    
    def to_dict(self):
        return self.__dict__
    
    def save_json(self, filename):
        with open(filename, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load_json(cls, filename):
        with open(filename, 'r') as f:
            data = json.load(f)
        valid_fields = {field.name for field in fields(cls)}
        data = {key: value for key, value in data.items() if key in valid_fields}
        return cls(**data)


def get_default_ligo_config():
    config = DataGenConfig()
    config.detector_type = "LIGO"
    config.approximant = "SEOBNRv4"
    config.target_snr = 30.0
    config.output_dir = f"dataset_ligo_snr{int(config.target_snr)}"
    return config


def get_default_et_config():
    config = DataGenConfig()
    config.detector_type = "ET"
    config.approximant = "SEOBNRv4"
    config.target_snr = 30.0
    config.f_cutoff_hz = 20.0
    config.output_dir = f"dataset_et_snr{int(config.target_snr)}"
    return config
