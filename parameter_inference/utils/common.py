import torch
import math
import random
import numpy as np
import os
from contextlib import nullcontext
from datetime import datetime
from config.config import Config


def set_seed(seed):
    """
    Set random seeds for reproducibility (NOTE: in some cases the reproducibility is limited even with fixed seed)
    """
    random.seed(seed)  
    np.random.seed(seed)   
    torch.manual_seed(seed)   
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  
    torch.backends.cudnn.deterministic = True  
    torch.backends.cudnn.benchmark = False


def configure_torch_performance(config: Config, device):
    """
    Apply GPU performance settings after seeding. This intentionally overrides
    the reproducibility-oriented cuDNN defaults from set_seed when requested.
    """
    perf = getattr(config, "performance", None)
    if perf is None:
        return

    if torch.cuda.is_available() and getattr(device, "type", str(device)).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = bool(perf.allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(perf.allow_tf32)

    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision(perf.matmul_precision)

    torch.backends.cudnn.benchmark = bool(perf.cudnn_benchmark)
    torch.backends.cudnn.deterministic = bool(perf.deterministic)


def get_amp_dtype(dtype_name: str):
    dtype_name = str(dtype_name).lower()
    if dtype_name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if dtype_name in ("fp16", "float16", "half"):
        return torch.float16
    return torch.float32


def autocast_context(config: Config, device):
    perf = getattr(config, "performance", None)
    if perf is None or not perf.amp:
        return nullcontext()

    device_type = getattr(device, "type", str(device))
    if device_type != "cuda":
        return nullcontext()

    dtype = get_amp_dtype(perf.amp_dtype)
    if dtype == torch.float32:
        return nullcontext()

    return torch.autocast(device_type="cuda", dtype=dtype)


def make_adamw(params, lr, weight_decay=0.0, config: Config = None, device=None):
    """
    Use fused AdamW on CUDA when available, otherwise fall back to standard AdamW.
    """
    params = list(params)
    use_fused = bool(getattr(getattr(config, "performance", None), "fused_adamw", False))
    device_type = getattr(device, "type", str(device)) if device is not None else "cpu"

    if use_fused and device_type == "cuda":
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        except TypeError:
            pass
        except RuntimeError:
            pass

    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 0.5,
    last_epoch: int = -1,):
    """
    Code taken from pytorch library: https://docs.pytorch.org/torchtune/0.2/_modules/torchtune/modules/lr_schedulers.html#get_cosine_schedule_with_warmup
    """

    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return current_step / max(1, num_warmup_steps)

        progress = (current_step - num_warmup_steps) / max(
            1, num_training_steps - num_warmup_steps
        )

        cosine_lr_multiple = 0.5 * (
            1.0 + math.cos(math.pi * num_cycles * 2.0 * progress)
        )
        return max(0.0, cosine_lr_multiple)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch)


def save_experiment_info(config: Config, output_dir: str, experiment_type: str = "training"):
    """
    Saves the configuration and a timestamp for the experiment.
    
    Args:
        config: Configuration object
        output_dir: Directory to save experiment info
        experiment_type: Type of experiment ("training" or "pretrain")
    """
    os.makedirs(output_dir, exist_ok=True)
    
    config_file = os.path.join(output_dir, f"{experiment_type}_config.json")
    config.save_json(config_file)
    
    timestamp_file = os.path.join(output_dir, "timestamp.txt")
    with open(timestamp_file, 'w') as f:
        f.write(f"{experiment_type.capitalize()} Experiment: {config.experiment_name}\n")
        f.write(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Output Directory: {output_dir}\n")
        
        if experiment_type == "pretrain":
            f.write(f"WandB Project: {config.pretrain.project}\n")
            f.write(f"Epochs: {config.pretrain.epochs}\n")
            f.write(f"Learning Rate: {config.pretrain.lr}\n")
        else:
            f.write(f"WandB Project: {config.wandb.project}\n")
            f.write(f"Epochs: {config.wandb.hyperparameters.get('epochs', 'unknown')}\n")
            f.write(f"Learning Rate: {config.wandb.hyperparameters.get('lr', 'unknown')}\n")
