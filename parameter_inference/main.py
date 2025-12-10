#----------------------------------------------------------#
import torch
import torch.optim as optim
from joblib import dump
import os
import argparse
#----------------------------------------------------------#
from config.config import Config, get_default_config
from trainer.trainer import Trainer
from loss_functions import loss_fun as custom_losses
from dataset.dataset import get_dataset, get_loaders
from models.encoder_transformer import get_model_by_name
from utils.common import set_seed, get_cosine_schedule_with_warmup, save_experiment_info



def get_model(config, device):
    """
    Get model based on config using factory function
    """
    return get_model_by_name(config, device)

def get_data_loaders(config):
    """
    Get data loaders based on config
    """
    print("Loading dataset...")
    
    try:
        # check the val_path and test_path, if these paths are not provided, the training dataset will be split
        train, train_masks, val, val_masks, test, test_masks, y_train, y_val, y_test, scaler2 = get_dataset(config.dataset, config.dataset.val_path, config.dataset.test_path)
        
        train_loader, val_loader, test_loader = get_loaders(
            config.dataset, train, train_masks, val, val_masks, y_train, y_val, False, test, test_masks, y_test
        )
        
        #print(f"Train data shape: {train.shape}")
        print(f"Train loader size: {len(train_loader)}")
        print(f"Val loader size: {len(val_loader)}")
        print(f"Test loader size: {len(test_loader)}")
        
        return train_loader, val_loader, test_loader, scaler2
    except Exception as e:
        print(f"Error loading dataset: {str(e)}")
        raise

def get_loss_optimizer_scheduler(model, config, train_loader):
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
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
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

def make(config, device):
    """
    Create all components for the experiment
    """
    model = get_model(config, device)
    train_loader, val_loader, test_loader, scaler2 = get_data_loaders(config)

    if config.dataset.pretrained:
      pretrained_weights_path = config.dataset.pretrained_model_path
      if os.path.exists(pretrained_weights_path):
        print(f"Loading pre-trained shared weights from: {pretrained_weights_path}")
        pretrained_shared_weights = torch.load(pretrained_weights_path, map_location=device)
      else:
        print(f"Warning: Pre-trained weights file not found at {pretrained_weights_path}. Starting fine-tuning from scratch.")
        pretrained_shared_weights = None
    
      if pretrained_shared_weights is not None:
        try:
          model.feature_extractor.load_state_dict(pretrained_shared_weights['feature_extractor'])
          print("Loaded weights for feature_extractor.")

          model.projection.load_state_dict(pretrained_shared_weights['projection'])
          print("Loaded weights for projection.")

          model.transformer_encoder.load_state_dict(pretrained_shared_weights['transformer_encoder'])
          print("Loaded weights for transformer_encoder.")

          model.pos_encoder.load_state_dict({"pe": pretrained_shared_weights['pos_encoder.pe']}, strict=False)
          print("Loaded buffer for pos_encoder.")

          print("Successfully loaded pre-trained weights into the fine-tuning model.")

        except KeyError as e:
          print(f"Error loading weights: Missing key {e}. Check saved dictionary structure.")
        except RuntimeError as e:
          print(f"Error loading weights: Mismatched keys or layers {e}. Check model definitions.")
        except Exception as e:
          print(f"An unexpected error occurred during weight loading: {e}")

    loss_function, optimizer, scheduler = get_loss_optimizer_scheduler(model, config, train_loader)
    
    return model, train_loader, val_loader, test_loader, loss_function, optimizer, scheduler, scaler2


def model_pipeline(config, output_dir="experiments"):
    """
    Run the model pipeline with the given config
    """
    experiment_slug = config.experiment_name.replace(", ", "_").replace(" ", "_")
    #experiment_slug = config.experiment_name
    experiment_dir = os.path.join(output_dir, experiment_slug)

    print(f"Saving experiment '{config.experiment_name}' to directory: {experiment_dir}")
    
    save_experiment_info(config, experiment_dir, "training")
    
    # Initialize wandb only if use_wandb is True
    if config.wandb.use_wandb:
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


    set_seed(config.dataset.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Learning rate: {config.wandb.hyperparameters['lr']}")
    
    model, train_loader, val_loader, test_loader, loss_function, optimizer, scheduler, scaler2 = make(config, device)
    
    print(f"Model architecture: {config.wandb.hyperparameters.get('architecture', 'unknown')}")
    print(model)
    
    target_dim = config.wandb.hyperparameters.get("out_dim", 2)
    target_names = config.wandb.hyperparameters.get("target_names", [f'target{i+1}' for i in range(target_dim)])

    print(experiment_dir)

    scaler_name = 'minmax_scaler.joblib'

    dump(scaler2, os.path.join(experiment_dir, scaler_name))

    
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
        wandb_config=config.wandb.hyperparameters
    )
    
    trainer.train(resume_training=False)
    
    # Test the model
    test_results_dir = os.path.join(experiment_dir, "test_results")
    use_test_loader = config.wandb.hyperparameters.get("use_test_loader", True)
    results = trainer.test(mc_dropout_enabled=True, num_mc_samples = 100, test_loader = use_test_loader, output_dir = test_results_dir)
    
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
    
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    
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
    if config.wandb.use_wandb:
        try:
            import wandb
            wandb.login()
        except ImportError:
            print("Warning: wandb not installed. Disabling wandb logging.")
            config.wandb.use_wandb = False
    
    model_pipeline(config, args.output_dir)

