from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import json
import os

"""
Configuration file for experiments.

The most simple way to run experiment is to select all experiment parameters here and then run: python3 main.py, the config file will be stored locally and if you use wandb then it will be uploaded to your wandb account too
"""

@dataclass
class DatasetConfig:
    # Basic dataset parameters
    name: str = "Datasetnoise" # default, please use this dataset

    # path to the train dataset, put here your dataset path
    simGWpath: str = ''

    # path to the test and validation dataset
    val_path: str = ''
    test_path: str = ''

    # for testing the trained model
    output_dir: str = 'test_results'

    # basic settings    
    shuffle: bool = True
    batch_size: int = 250
    num_workers: int = 4
    pin_memory: bool = True

    # load pretrained weights if initialized
    pretrained: bool = False
    pretrained_model_path: str = ''  
    
    # sizes of test and val split
    test_size: float = 0.1      
    test_ratio: float = 0.1/0.9     
        
    seed: int = 42
    t_samples: int = 4096
    
    # if we want to use minmax or standardization on the targets
    normalize: bool = False
    min_max: bool = True
    scale_targets: bool = True # important for convergence and proper training
    

@dataclass
class WandBConfig:
    project: str = "gravibert_experiments"
    entity: str = "default_entity"
    log_interval: int = 10
    use_wandb: bool = True
    hyperparameters: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        
        self.hyperparameters = {
            

            "architecture": "GraviBERT",  
            "lr": 5e-4,
            "epochs": 120,         
            "loss_function": "MSE",
            "loss_w": [1.0,1.0,10.0], 
            "huber_delta": 0.1,
            "optimizer": "AdamW",  
            "momentum": 0.9,  
            "weight_decay": 0.01,  
            "scheduler": "CosineWithWarmup", #[CosineWithWarmup, ReduceLROnPlateau] The trainer code can handle different types of schedulers
            "scheduler_gamma": 0.9,  
            "scheduler_step_size": 10,
            "warmup_ratio": 0.1,           
            "min_lr_ratio": 0.01,
            "total_steps": None, 
            
            
            "early_stopping_patience": None, # we use best checkpoint strategy, this proved to be better than stopping after x epochs
            "accumulation_steps": 1, # --> 1 = basic, classic training
            "log_interval": 10,
            "visualize": False, # not working now
            "use_test_loader": True,
            "target_names": ["mass1", "mass2", "ef", "d"],
            
            # Encoder
            "encoding":'sinusoidal', 
            "num_layers": 4,
            "dim_feedforward": 512,
            "n_heads": 4,
            "seq_len": 4096, 
            "d_model": 256,
            "dropout": 0.1,
            "input_size": 1,
            "out_dim": 4,
            "activation": "gelu",
            "feature_extractor": "Inception time network",
            

            # Mass regresion head
            "hidden_dims": [64],
            "mass_constraint": "raw",

            # Inception time
            'initial_conv_out_channels':  64, 
            'num_blocks': 3, 
            'modules_per_block':  3, 
            'bottleneck_channels_module':  32,
            'filters_per_branch_module': [32, 48, 64], 
            'kernel_sizes_module': [10, 20, 40],
            'downsample_stride': 2,      
            'downsample_kernel':  2,

            
            
            "details": "", # details for the WandB, this is just to have more information about experiment stored
            "filters": "time domain"
        }
    
    def update_from_dataset(self, dataset_config: DatasetConfig):
        """
        Update hyperparameters from dataset configuration
        """
        self.hyperparameters.update({
            "t_samples": dataset_config.t_samples,
            "batch_size": dataset_config.batch_size,
            "seed": dataset_config.seed,
            "normalize": dataset_config.normalize,
            "min_max": dataset_config.min_max,
            "name": dataset_config.name,
            "seq_len": dataset_config.t_samples,
        })


@dataclass
class PretrainConfig:
    """
    Configuration settings specific to the pre-training task.
    """
    project: str = "GraviBERT-Pretraining"
    pretrain_output_dir: str = "pretraining"
    epochs: int = 200
    batch_size: int = 256
    lr: float = 1e-4
    masking_ratio: float = 0.15
    mask_segment_len: int = 32


@dataclass
class PerformanceConfig:
    """
    Runtime performance options. Defaults are chosen for modern NVIDIA GPUs
    such as H100 while keeping numerics close to the FP32 baseline.
    """
    amp: bool = True
    amp_dtype: str = "bf16"
    allow_tf32: bool = True
    matmul_precision: str = "high"
    cudnn_benchmark: bool = True
    deterministic: bool = False
    fused_adamw: bool = True
    zero_grad_set_to_none: bool = True
    non_blocking_transfer: bool = True
    ddp_gradient_as_bucket_view: bool = True
    ddp_static_graph: bool = False
    compile_model: bool = False
    sync_batchnorm: bool = True
    gradient_debug: bool = False
    nonfinite_check_interval: int = 0
    progress_update_interval: int = 20


@dataclass
class Config:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    wandb: WandBConfig = field(default_factory=WandBConfig)
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)

    experiment_name: str = "reproducibility, snr10, nogaussian, small"
    output_dir: str = "configurations"  
    
    def __post_init__(self):
        """
        Initialize WandB configuration with dataset parameters
        """
        self.wandb.update_from_dataset(self.dataset)
        
    
    def to_dict(self):
        """
        Convert config to dictionary for saving/loading
        """
        return {
            "dataset": self.dataset.__dict__,
            "wandb": {
                "project": self.wandb.project,
                "entity": self.wandb.entity,
                "log_interval": self.wandb.log_interval,
                "use_wandb": self.wandb.use_wandb,
                "hyperparameters": self.wandb.hyperparameters
            },
            "pretrain": self.pretrain.__dict__,
            "performance": self.performance.__dict__,
            "experiment_name": self.experiment_name,
            "output_dir": self.output_dir
        }
    
    def save_json(self, filename=None):
        """
        Save configuration to JSON file
        """
        if filename is None:
            os.makedirs(self.output_dir, exist_ok=True)
            filename = os.path.join(self.output_dir, f"{self.experiment_name}.json")
        
        with open(filename, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        
        return filename
    
    @classmethod
    def load_json(cls, filename):
        """
        Load configuration from JSON file
        """
        with open(filename, 'r') as f:
            config_dict = json.load(f)
        
        dataset_config = DatasetConfig(**config_dict.get('dataset', {}))
        
        wandb_dict = config_dict.get('wandb', {})
        wandb_config = WandBConfig(
            project=wandb_dict.get('project', "test_model"),
            entity=wandb_dict.get('entity', "default_entity"),
            log_interval=wandb_dict.get('log_interval', 10),
            use_wandb=wandb_dict.get('use_wandb', True)
        )
        
        wandb_config.hyperparameters = wandb_dict.get('hyperparameters', {})
        
        pretrain_config = PretrainConfig(**config_dict.get('pretrain', {}))
        performance_config = PerformanceConfig(**config_dict.get('performance', {}))
        
        config = cls(
            dataset=dataset_config,
            wandb=wandb_config,
            pretrain=pretrain_config,
            performance=performance_config,
            experiment_name=config_dict.get('experiment_name', "default_experiment"),
            output_dir=config_dict.get('output_dir', "configurations")
        )
        
        return config
    
    def update_hyperparameter(self, key, value):
        """
        Update a single hyperparameter
        """
        self.wandb.hyperparameters[key] = value
        
        # special case for seq_len which should match t_samples
        if key == "t_samples" and hasattr(self.dataset, "t_samples"):
            self.dataset.t_samples = value
            self.wandb.hyperparameters["seq_len"] = value
        elif key == "seq_len" and hasattr(self.dataset, "t_samples"):
            self.dataset.t_samples = value


# create a default configuration
def get_default_config():
    """
    Get the default configuration
    """
    return Config()
