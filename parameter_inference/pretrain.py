#----------------------------------------------------------#
import torch
import os
import argparse
import time
from contextlib import contextmanager
from torch.nn.parallel import DistributedDataParallel as DDP
from datetime import datetime
#----------------------------------------------------------#
from config.config import Config, get_default_config
from dataset.dataset import get_pretraining_dataloaders
from models.encoder_transformer import GraviBERT, GWPretrainer
from trainer.pretrainer import PreTrainer
from utils.common import (
    configure_torch_performance,
    get_cosine_schedule_with_warmup,
    make_adamw,
    save_experiment_info,
    set_seed,
)
from utils.distributed import (
    barrier,
    broadcast_object,
    cleanup_distributed,
    init_distributed,
    setup_rank0_print,
)


def _timing_enabled() -> bool:
    return os.environ.get("GRAVIBERT_TIMING", "0").strip().lower() in {"1", "true", "yes", "y", "on"}


@contextmanager
def timed_phase(label: str, distributed_context=None, synchronize: bool = True):
    """
    Print rank-0 wall time for setup phases when GRAVIBERT_TIMING=1.

    With synchronize=True, the elapsed time includes waiting for all DDP ranks,
    which is usually what we want when diagnosing startup delays on multi-node jobs.
    """
    enabled = _timing_enabled()
    if enabled and synchronize and distributed_context is not None and distributed_context.distributed:
        barrier()

    start = time.perf_counter()
    try:
        yield
    except Exception:
        if enabled:
            elapsed = time.perf_counter() - start
            print(f"[timing] {label}: FAILED after {elapsed:.3f}s")
        raise
    else:
        if enabled and synchronize and distributed_context is not None and distributed_context.distributed:
            barrier()
        if enabled:
            elapsed = time.perf_counter() - start
            print(f"[timing] {label}: {elapsed:.3f}s")


def pretrain_pipeline(config: Config, distributed_context=None):
    """
    Sets up and runs the self-supervised pre-training pipeline.
    """

    with timed_phase("pretrain setup: wandb/save experiment metadata", distributed_context):
        # Initialize wandb only if use_wandb is True
        is_main_process = distributed_context.is_main_process if distributed_context is not None else True

        if config.wandb.use_wandb and is_main_process:
            try:
                import wandb
                if wandb.run is None:
                    wandb.init(
                        project=config.pretrain.project,
                        name=config.experiment_name + "_pretrain",
                        config=config.to_dict() # Log the entire configuration
                    )
            except ImportError:
                print("Warning: wandb not installed. Continuing without wandb logging.")
                config.wandb.use_wandb = False
        elif not is_main_process:
            config.wandb.use_wandb = False

        if is_main_process:
            save_experiment_info(config, config.pretrain.pretrain_output_dir, "pretrain")
        barrier()

    device = distributed_context.device if distributed_context is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Use the same seed on every rank for identical model initialization.
    # Rank-specific dataloader/masking seeds are handled inside dataset.py.
    with timed_phase("pretrain setup: seed/performance config", distributed_context):
        set_seed(config.dataset.seed)
        configure_torch_performance(config, device)

    with timed_phase("pretrain setup: load HDF5 data and create DataLoaders", distributed_context):
        train_loader, val_loader = get_pretraining_dataloaders(
            train_file_path=config.dataset.simGWpath,
            val_file_path=config.dataset.val_path,
            batch_size=config.pretrain.batch_size,
            masking_ratio=config.pretrain.masking_ratio,
            mask_segment_mean_len=config.pretrain.mask_segment_len,
            num_workers=config.dataset.num_workers,
            pin_memory=config.dataset.pin_memory,
            seed=config.dataset.seed,
            distributed=distributed_context.distributed if distributed_context is not None else False,
            rank=distributed_context.rank if distributed_context is not None else 0,
            world_size=distributed_context.world_size if distributed_context is not None else 1,
        )

    with timed_phase("pretrain setup: build GraviBERT model and move to GPU", distributed_context):
        gravibert_model = GraviBERT(config, device).to(device)

    with timed_phase("pretrain setup: build MAE pretrainer wrapper", distributed_context):
        mae_model = GWPretrainer(gravibert_model, device=device).to(device)

    with timed_phase("pretrain setup: SyncBatchNorm/compile/DDP wrap", distributed_context):
        if distributed_context is not None and distributed_context.distributed:
            if device.type == "cuda" and config.performance.sync_batchnorm:
                mae_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(mae_model)
            if config.performance.compile_model and hasattr(torch, "compile"):
                mae_model = torch.compile(mae_model)
            ddp_kwargs = {}
            if device.type == "cuda":
                ddp_kwargs = {
                    "device_ids": [distributed_context.local_rank],
                    "output_device": distributed_context.local_rank,
                    "gradient_as_bucket_view": config.performance.ddp_gradient_as_bucket_view,
                }
                if config.performance.ddp_static_graph:
                    ddp_kwargs["static_graph"] = True
            mae_model = DDP(mae_model, **ddp_kwargs)
            print(
                f"Wrapped pretraining model with DistributedDataParallel "
                f"(rank={distributed_context.rank}, world_size={distributed_context.world_size})."
            )
        elif config.performance.compile_model and hasattr(torch, "compile"):
            mae_model = torch.compile(mae_model)

    with timed_phase("pretrain setup: optimizer and scheduler", distributed_context):
        optimizer = make_adamw(
            mae_model.parameters(),
            lr=config.pretrain.lr,
            weight_decay=config.wandb.hyperparameters.get("weight_decay", 0.01),
            config=config,
            device=device,
        )

        warmup_ratio = config.wandb.hyperparameters.get("warmup_ratio", 0.1) # usually 0.1
        steps_per_epoch = len(train_loader)
        total_steps = steps_per_epoch * config.pretrain.epochs if steps_per_epoch > 0 else None

        if total_steps is None:
            raise ValueError("total_steps must be calculated for CosineWithWarmup scheduler")

        warmup_steps = int(total_steps * warmup_ratio)

        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

    with timed_phase("pretrain setup: initialize PreTrainer", distributed_context):
        pretrainer = PreTrainer(
            model=mae_model,
            optimizer=optimizer,
            scheduler=scheduler,
            train_loader=train_loader,
            val_loader=val_loader,
            save_dir=config.pretrain.pretrain_output_dir,
            num_epochs=config.pretrain.epochs,
            device=device,
            use_wandb=config.wandb.use_wandb,
            distributed=distributed_context.distributed if distributed_context is not None else False,
            rank=distributed_context.rank if distributed_context is not None else 0,
            world_size=distributed_context.world_size if distributed_context is not None else 1,
            config=config,
        )

    with timed_phase("pretrain execution: full pretrainer.pretrain()", distributed_context, synchronize=False):
        pretrainer.pretrain()

    # Close wandb run if it was used
    if config.wandb.use_wandb:
        try:
            import wandb
            wandb.finish()
        except ImportError:
            pass

    print("Pre-training finished successfully.")


def parse_args():
    """
    Parses command-line arguments for pre-training.
    """
    parser = argparse.ArgumentParser(description='Run Pre-training for GW models.')
    parser.add_argument('--config', type=str, help='Path to the pre-training JSON configuration file.')
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0, help='Ignored; accepted for launcher compatibility')
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    distributed_context = init_distributed()
    setup_rank0_print(distributed_context.is_main_process)

    try:
        config = None

        if args.config:
            if os.path.exists(args.config):
                print(f"Loading configuration from: {args.config}")
                with timed_phase("main: load configuration JSON", distributed_context):
                    config = Config.load_json(args.config)
            else:
                print(f"Error: Config file not found at {args.config}")
                exit() # Exit if the specified config is not found

        else:
            # A default run might not be as useful for pre-training,
            # but you can keep it for simple tests.
            print("No config specified. Running with default parameters.")
            config = get_default_config()

        if config:
            # Login to wandb only if use_wandb is True
            if config.wandb.use_wandb and distributed_context.is_main_process:
                try:
                    import wandb
                    wandb.login()
                except ImportError:
                    print("Warning: wandb not installed. Disabling wandb logging.")
                    config.wandb.use_wandb = False
            elif not distributed_context.is_main_process:
                config.wandb.use_wandb = False

            with timed_phase("main: create/broadcast output directory name", distributed_context):
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S') if distributed_context.is_main_process else None
                timestamp = broadcast_object(timestamp, src=0)
                config.pretrain.pretrain_output_dir = os.path.join("experiments", f"{config.experiment_name}_pretrain_{timestamp}")

            # Run the pre-training pipeline
            pretrain_pipeline(config, distributed_context)
    finally:
        cleanup_distributed()
