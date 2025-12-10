#----------------------------------------------------------#
import torch
import os
import argparse
from datetime import datetime
#----------------------------------------------------------#
from config.config import Config, get_default_config
from dataset.dataset import get_pretraining_dataloaders
from models.encoder_transformer import GraviBERT, GWPretrainer
from trainer.pretrainer import PreTrainer
from utils.common import get_cosine_schedule_with_warmup, save_experiment_info



def pretrain_pipeline(config: Config):
    """
    Sets up and runs the self-supervised pre-training pipeline.
    """
    
    # Initialize wandb only if use_wandb is True
    if config.wandb.use_wandb:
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
 
    save_experiment_info(config, config.pretrain.pretrain_output_dir, "pretrain")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    train_loader, val_loader = get_pretraining_dataloaders(
        train_file_path=config.dataset.simGWpath,
        val_file_path=config.dataset.val_path,
        batch_size=config.pretrain.batch_size,
        masking_ratio=config.pretrain.masking_ratio,
        mask_segment_mean_len=config.pretrain.mask_segment_len
    )

    gravibert_model = GraviBERT(config, device).to(device)

    mae_model = GWPretrainer(gravibert_model).to(device)
    
    optimizer = torch.optim.AdamW(mae_model.parameters(), lr=config.pretrain.lr)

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
    
    pretrainer = PreTrainer(
        model=mae_model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        save_dir=config.pretrain.pretrain_output_dir,
        num_epochs=config.pretrain.epochs,
        device=device,
        use_wandb=config.wandb.use_wandb
    )
    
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
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    config = None
    
    if args.config:
        if os.path.exists(args.config):
            print(f"Loading configuration from: {args.config}")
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
        if config.wandb.use_wandb:
            try:
                import wandb
                wandb.login()
            except ImportError:
                print("Warning: wandb not installed. Disabling wandb logging.")
                config.wandb.use_wandb = False
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        config.pretrain.pretrain_output_dir = os.path.join("experiments", f"{config.experiment_name}_pretrain_{timestamp}")
        
        # Run the pre-training pipeline
        pretrain_pipeline(config)