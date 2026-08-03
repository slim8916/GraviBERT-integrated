#----------------------------------------------------------#
import torch
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from joblib import dump
import os
import argparse
#----------------------------------------------------------#
from config.config import Config, get_default_config
from trainer.trainer import Trainer
from loss_functions import loss_fun as custom_losses
from dataset.dataset import get_dataset, get_loaders
from models.encoder_transformer import get_model_by_name
from utils.common import (
    configure_torch_performance,
    get_cosine_schedule_with_warmup,
    make_adamw,
    save_experiment_info,
    set_seed,
)
from utils.distributed import (
    barrier,
    cleanup_distributed,
    init_distributed,
    setup_rank0_print,
    unwrap_model,
)



def get_model(config, device):
    """
    Get model based on config using factory function
    """
    return get_model_by_name(config, device)

def get_data_loaders(config, distributed_context=None):
    """
    Get data loaders based on config
    """
    print("Loading dataset...")

    try:
        # check the val_path and test_path, if these paths are not provided, the training dataset will be split
        train, train_masks, val, val_masks, test, test_masks, y_train, y_val, y_test, scaler2 = get_dataset(config.dataset, config.dataset.val_path, config.dataset.test_path)

        distributed = distributed_context.distributed if distributed_context is not None else False
        rank = distributed_context.rank if distributed_context is not None else 0
        world_size = distributed_context.world_size if distributed_context is not None else 1

        train_loader, val_loader, test_loader = get_loaders(
            config.dataset,
            train,
            train_masks,
            val,
            val_masks,
            y_train,
            y_val,
            False,
            test,
            test_masks,
            y_test,
            distributed=distributed,
            rank=rank,
            world_size=world_size,
        )

        #print(f"Train data shape: {train.shape}")
        print(f"Train loader size: {len(train_loader)}")
        print(f"Val loader size: {len(val_loader)}")
        print(f"Test loader size: {len(test_loader)}")

        return train_loader, val_loader, test_loader, scaler2
    except Exception as e:
        print(f"Error loading dataset: {str(e)}")
        raise

def get_loss_optimizer_scheduler(model, config, train_loader, device=None):
    """
    Get loss function, optimizer and scheduler based on config
    """

    loss_type = config.wandb.hyperparameters.get("loss_function", "MSE")

    if loss_type == "MSE":
        loss_function = torch.nn.MSELoss()

    elif loss_type == "Huber":
        delta = config.wandb.hyperparameters.get("huber_delta", 0.1)
        loss_function = torch.nn.HuberLoss(delta=delta)

    elif loss_type == "LMSE":
        loss_function = custom_losses.LMSELoss()

    elif loss_type == "RMSLE":
        loss_function = custom_losses.RMSLELoss()

    elif loss_type == "MassRatioLoss":
        loss_function = custom_losses.MassRatioLoss()

    elif loss_type == "WMSE":
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = torch.tensor(config.wandb.hyperparameters.get("loss_w", [1.0,1.0,2.0,2.0]))
        weights = weights.to(device)
        loss_function = custom_losses.WeightedMSELoss(weights)

    elif loss_type == "L1Loss":
        loss_function = torch.nn.L1Loss()

    elif loss_type == "SmoothL1":
        loss_function = torch.nn.SmoothL1Loss()

    else:
        raise ValueError(f"Unknown loss function: {loss_type}")

    print(f"Using loss function: {loss_type}")

    optimizer_type = config.wandb.hyperparameters.get("optimizer", "Adam")
    lr = config.wandb.hyperparameters.get("lr", 0.0001)

    if optimizer_type == "Adam":
        optimizer = optim.Adam(model.parameters(), lr=lr)

    elif optimizer_type == "SGD":
        momentum = config.wandb.hyperparameters.get("momentum", 0.9)
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum)

    elif optimizer_type == "AdamW":
        weight_decay = config.wandb.hyperparameters.get("weight_decay", 0.01)
        optimizer = make_adamw(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            config=config,
            device=device,
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_type}")

    print(f"Using optimizer: {optimizer_type}, Learning Rate: {lr}")

    scheduler_type = config.wandb.hyperparameters.get("scheduler", None)

    if scheduler_type == "Exponential":
        gamma = config.wandb.hyperparameters.get("scheduler_gamma", 0.9)
        scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)

    elif scheduler_type == "StepLR":
        step_size = config.wandb.hyperparameters.get("scheduler_step_size", 10)
        gamma = config.wandb.hyperparameters.get("scheduler_gamma", 0.9)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

    elif scheduler_type == "ReduceLROnPlateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)

    elif scheduler_type == "CosineWithWarmup":

        warmup_ratio = config.wandb.hyperparameters.get("warmup_ratio", 0.1)
        steps_per_epoch = len(train_loader)
        total_steps = steps_per_epoch * config.wandb.hyperparameters.get("epochs", 50)

        if total_steps is None:
            raise ValueError("total_steps must be calculated for CosineWithWarmup scheduler")

        warmup_steps = int(total_steps * warmup_ratio)


        scheduler = get_cosine_schedule_with_warmup(optimizer = optimizer, num_warmup_steps = warmup_steps, num_training_steps = total_steps)

    elif scheduler_type is None:
        scheduler = None

    else:
        raise ValueError(f"Unknown scheduler: {scheduler_type}")

    if scheduler:
        print(f"Using scheduler: {scheduler_type}")

    return loss_function, optimizer, scheduler


def _strip_state_dict_prefixes(state_dict, prefixes=("module.", "_orig_mod.")):
    """
    Normalize state-dict keys saved from DDP or torch.compile wrappers.
    """
    normalized = {}
    for key, value in state_dict.items():
        clean_key = key
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if clean_key.startswith(prefix):
                    clean_key = clean_key[len(prefix):]
                    changed = True
        normalized[clean_key] = value
    return normalized


def _extract_prefixed_state_dict(flat_state_dict, prefix):
    """
    Extract a module state dict from a flat model state dict.

    Example:
      feature_extractor.initial_conv.0.weight -> initial_conv.0.weight
    """
    marker = prefix + "."
    return {
        key[len(marker):]: value
        for key, value in flat_state_dict.items()
        if key.startswith(marker)
    }


def load_pretrained_shared_weights(model, checkpoint):
    """
    Load encoder/shared pretraining weights into the fine-tuning model.

    Supported checkpoint formats:
      1. Nested pretraining format saved by this repo:
         {
             "feature_extractor": state_dict,
             "projection": state_dict,
             "transformer_encoder": state_dict,
             "pos_encoder.pe": tensor
         }

      2. Flat author/full-model state dict:
         {
             "feature_extractor....": tensor,
             "projection....": tensor,
             "transformer_encoder....": tensor,
             "pos_encoder.pe": tensor,
             ...
         }

      3. Training checkpoint wrapper containing "model_state_dict".
    """
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected checkpoint to be a dict, got {type(checkpoint).__name__}")

    # Format 1: nested shared-weight dict produced by PreTrainer._save_best_weights().
    if isinstance(checkpoint.get("feature_extractor"), dict):
        model.feature_extractor.load_state_dict(checkpoint["feature_extractor"])
        print("Loaded weights for feature_extractor.")

        model.projection.load_state_dict(checkpoint["projection"])
        print("Loaded weights for projection.")

        model.transformer_encoder.load_state_dict(checkpoint["transformer_encoder"])
        print("Loaded weights for transformer_encoder.")

        if "pos_encoder.pe" in checkpoint:
            model.pos_encoder.load_state_dict({"pe": checkpoint["pos_encoder.pe"]}, strict=False)
            print("Loaded buffer for pos_encoder.")
        else:
            print("Warning: pos_encoder.pe not found in pretrained checkpoint.")

        return "nested_shared_weights"

    # Format 2/3: flat state dict, possibly saved from DDP or torch.compile.
    flat_state_dict = _strip_state_dict_prefixes(checkpoint)
    feature_extractor_state = _extract_prefixed_state_dict(flat_state_dict, "feature_extractor")
    projection_state = _extract_prefixed_state_dict(flat_state_dict, "projection")
    transformer_state = _extract_prefixed_state_dict(flat_state_dict, "transformer_encoder")

    missing_modules = [
        name for name, state in (
            ("feature_extractor", feature_extractor_state),
            ("projection", projection_state),
            ("transformer_encoder", transformer_state),
        )
        if not state
    ]
    if missing_modules:
        available = ", ".join(list(flat_state_dict.keys())[:10])
        raise KeyError(
            f"Could not find pretrained module keys for: {missing_modules}. "
            f"First checkpoint keys: {available}"
        )

    model.feature_extractor.load_state_dict(feature_extractor_state)
    print("Loaded flat-state-dict weights for feature_extractor.")

    model.projection.load_state_dict(projection_state)
    print("Loaded flat-state-dict weights for projection.")

    model.transformer_encoder.load_state_dict(transformer_state)
    print("Loaded flat-state-dict weights for transformer_encoder.")

    if "pos_encoder.pe" in flat_state_dict:
        model.pos_encoder.load_state_dict({"pe": flat_state_dict["pos_encoder.pe"]}, strict=False)
        print("Loaded flat-state-dict buffer for pos_encoder.")
    else:
        print("Warning: pos_encoder.pe not found in pretrained checkpoint.")

    return "flat_state_dict"


def make(config, device, distributed_context=None):
    """
    Create all components for the experiment
    """
    model = get_model(config, device)
    train_loader, val_loader, test_loader, scaler2 = get_data_loaders(config, distributed_context)

    if config.dataset.pretrained:
      pretrained_weights_path = config.dataset.pretrained_model_path
      if os.path.exists(pretrained_weights_path):
        print(f"Loading pre-trained shared weights from: {pretrained_weights_path}")
        pretrained_shared_weights = torch.load(pretrained_weights_path, map_location=device, weights_only=True)
      else:
        print(f"Warning: Pre-trained weights file not found at {pretrained_weights_path}. Starting fine-tuning from scratch.")
        pretrained_shared_weights = None

      if pretrained_shared_weights is not None:
        try:
          checkpoint_format = load_pretrained_shared_weights(model, pretrained_shared_weights)
          print(f"Successfully loaded pre-trained weights into the fine-tuning model ({checkpoint_format}).")

        except KeyError as e:
          raise RuntimeError(f"Error loading weights: Missing key {e}. Check saved dictionary structure.") from e
        except RuntimeError as e:
          raise RuntimeError(f"Error loading weights: Mismatched keys or layers {e}. Check model definitions.") from e
        except Exception as e:
          raise RuntimeError(f"An unexpected error occurred during weight loading: {e}") from e

    if distributed_context is not None and distributed_context.distributed:
        if device.type == "cuda" and config.performance.sync_batchnorm:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        if config.performance.compile_model and hasattr(torch, "compile"):
            model = torch.compile(model)
        ddp_kwargs = {}
        if device.type == "cuda":
            ddp_kwargs = {
                "device_ids": [distributed_context.local_rank],
                "output_device": distributed_context.local_rank,
                "gradient_as_bucket_view": config.performance.ddp_gradient_as_bucket_view,
            }
            if config.performance.ddp_static_graph:
                ddp_kwargs["static_graph"] = True
        model = DDP(model, **ddp_kwargs)
        print(
            f"Wrapped model with DistributedDataParallel "
            f"(rank={distributed_context.rank}, world_size={distributed_context.world_size})."
        )
    elif config.performance.compile_model and hasattr(torch, "compile"):
        model = torch.compile(model)

    loss_function, optimizer, scheduler = get_loss_optimizer_scheduler(model, config, train_loader, device)

    return model, train_loader, val_loader, test_loader, loss_function, optimizer, scheduler, scaler2


def model_pipeline(config, output_dir="experiments", distributed_context=None):
    """
    Run the model pipeline with the given config
    """
    experiment_slug = config.experiment_name.replace(", ", "_").replace(" ", "_")
    #experiment_slug = config.experiment_name
    experiment_dir = os.path.join(output_dir, experiment_slug)
    is_main_process = distributed_context.is_main_process if distributed_context is not None else True

    print(f"Saving experiment '{config.experiment_name}' to directory: {experiment_dir}")

    if is_main_process:
        save_experiment_info(config, experiment_dir, "training")
    barrier()

    # Initialize wandb only if use_wandb is True
    if config.wandb.use_wandb and is_main_process:
        try:
            import wandb
            if wandb.run is None:
                wandb.init(
                    project=config.wandb.project,
                    name=config.experiment_name,
                    config=config.wandb.hyperparameters
                )
        except ImportError:
            print("Warning: wandb not installed. Continuing without wandb logging.")
            config.wandb.use_wandb = False
    elif not is_main_process:
        config.wandb.use_wandb = False


    set_seed(config.dataset.seed)

    device = distributed_context.device if distributed_context is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_torch_performance(config, device)
    print(f"Using device: {device}")
    print(f"Learning rate: {config.wandb.hyperparameters['lr']}")

    model, train_loader, val_loader, test_loader, loss_function, optimizer, scheduler, scaler2 = make(config, device, distributed_context)

    print(f"Model architecture: {config.wandb.hyperparameters.get('architecture', 'unknown')}")
    print(model)

    target_dim = config.wandb.hyperparameters.get("out_dim", 2)
    target_names = config.wandb.hyperparameters.get("target_names", [f'target{i+1}' for i in range(target_dim)])

    print(experiment_dir)

    scaler_name = 'minmax_scaler.joblib'

    if is_main_process:
        dump(scaler2, os.path.join(experiment_dir, scaler_name))
    barrier()


    trainer = Trainer(
        model=model,
        criterion=loss_function,
        optimizer=optimizer,
        scheduler=scheduler,
        scheduler_type = config.wandb.hyperparameters.get("scheduler", None),
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        num_epochs=config.wandb.hyperparameters["epochs"],
        save_dir=experiment_dir,
        scaler_y=scaler2,
        device=device,
        early_stopping_patience=config.wandb.hyperparameters.get("early_stopping_patience", 5),
        accumulation_steps=config.wandb.hyperparameters.get("accumulation_steps", 1),
        target_names=target_names,
        use_wandb=config.wandb.use_wandb,
        log_interval=config.wandb.hyperparameters.get("log_interval", 10),
        wandb_config=config.wandb.hyperparameters,
        distributed=distributed_context.distributed if distributed_context is not None else False,
        rank=distributed_context.rank if distributed_context is not None else 0,
        world_size=distributed_context.world_size if distributed_context is not None else 1,
        config=config,
    )

    trainer.train(resume_training=False)
    barrier()

    # Test the model
    test_results_dir = os.path.join(experiment_dir, "test_results")
    use_test_loader = config.wandb.hyperparameters.get("use_test_loader", True)
    if is_main_process:
        trainer.model = unwrap_model(trainer.model)
        results = trainer.test(mc_dropout_enabled=True, num_mc_samples = 100, test_loader = use_test_loader, output_dir = test_results_dir)
    else:
        results = {}
    barrier()

    # Close wandb run if it was used
    if config.wandb.use_wandb:
        try:
            import wandb
            wandb.finish()
        except ImportError:
            pass

    return model, results

def parse_args():
    """
    Parse command line arguments
    """
    parser = argparse.ArgumentParser(description='Run gravitational wave experiments')
    parser.add_argument('--config', type=str, help='Path to configuration JSON file')
    parser.add_argument('--output_dir', type=str, default='experiments', help='Output directory')
    parser.add_argument('--config_dir', type=str, default='configurations', help='Directory containing experiment configs')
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
                config = Config.load_json(args.config)
            else:
                print(f"Config file not found: {args.config}")
                exit(1)
        else:
            # Run with default config, this is the most common way to run experiment
            config = get_default_config()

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

        model_pipeline(config, args.output_dir, distributed_context)
    finally:
        cleanup_distributed()
