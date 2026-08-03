"""
Small utilities for optional PyTorch DistributedDataParallel training.

The code keeps the normal single-GPU path unchanged. DDP is enabled only when
WORLD_SIZE is explicitly set to a value greater than one, as done by torchrun
or by a job script that intentionally exports the distributed environment.
"""

import builtins
import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass
class DistributedContext:
    distributed: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0


def _env_int(name, default):
    value = os.environ.get(name)
    return int(value) if value is not None and value != "" else default


def init_distributed() -> DistributedContext:
    """
    Initialize torch.distributed from torchrun-style environment variables.

    Single-process execution remains unchanged. For multi-node runs, launch with
    torchrun or provide MASTER_ADDR/MASTER_PORT/RANK/WORLD_SIZE in the job script.
    """
    # Prefer torchrun's WORLD_SIZE. Fall back to SLURM only when this process
    # is actually one of the launched SLURM tasks; a plain sbatch script may
    # define SLURM_NTASKS even though it started only one Python process.
    slurm_world_size = os.environ.get("SLURM_NTASKS") if os.environ.get("SLURM_PROCID") is not None else None
    world_size = _env_int("WORLD_SIZE", int(slurm_world_size) if slurm_world_size else 1)
    rank = _env_int("RANK", _env_int("SLURM_PROCID", 0))
    local_rank = _env_int("LOCAL_RANK", _env_int("SLURM_LOCALID", 0))
    distributed = world_size > 1

    if distributed:
        missing = [name for name in ("MASTER_ADDR", "MASTER_PORT") if not os.environ.get(name)]
        if missing:
            raise RuntimeError(
                "DDP was requested because WORLD_SIZE or SLURM_NTASKS is greater than 1, but "
                f"the following environment variables are missing: {', '.join(missing)}. "
                "Launch with torchrun, or explicitly export MASTER_ADDR, MASTER_PORT, "
                "WORLD_SIZE, and per-process RANK before running this script."
            )

    if torch.cuda.is_available():
        if distributed:
            device_count = torch.cuda.device_count()
            if local_rank >= device_count:
                raise RuntimeError(
                    f"LOCAL_RANK={local_rank} but only {device_count} CUDA device(s) "
                    "are visible to this process."
                )
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    if distributed and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(
            backend=backend,
            init_method="env://",
            rank=rank,
            world_size=world_size,
        )

    return DistributedContext(
        distributed=distributed,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
    )


def cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def setup_rank0_print(is_main_process: bool):
    """Silence normal print calls on nonzero ranks."""
    original_print = builtins.print

    def rank_print(*args, **kwargs):
        force = kwargs.pop("force", False)
        if is_main_process or force:
            original_print(*args, **kwargs)

    builtins.print = rank_print


def barrier():
    if dist.is_available() and dist.is_initialized():
        if dist.get_backend() == "nccl" and torch.cuda.is_available():
            dist.barrier(device_ids=[torch.cuda.current_device()])
        else:
            dist.barrier()


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def reduce_sum_tensor(value, device):
    """Sum a scalar tensor/number over all DDP ranks."""
    tensor = value if torch.is_tensor(value) else torch.tensor(value, dtype=torch.float64, device=device)
    tensor = tensor.to(device=device, dtype=torch.float64)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def broadcast_object(value, src=0):
    """Broadcast a Python object from src rank to all ranks."""
    if dist.is_available() and dist.is_initialized():
        values = [value]
        dist.broadcast_object_list(values, src=src)
        return values[0]
    return value
