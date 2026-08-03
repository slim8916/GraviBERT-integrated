"""
Hyperparameter search tool for finding the best model. To know which hyperparameters were used for our experiments, please reffer to the paper.
The script needs to be properly run/tested, the training takes a long time
"""


import torch
import optuna
import os
import sys
import time
from tqdm import tqdm
from sklearn.metrics import r2_score
from functools import partial 

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../config')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../dataset')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../models')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../loss_functions')))

from config.config import Config, DatasetConfig, WandBConfig, get_default_config
from loss_functions.loss_fun import LMSELoss, RMSLELoss, WeightedMSELoss, MassRatioLoss 
from dataset.dataset import get_dataset, get_loaders
from models.encoder_transformer import get_model_by_name 

import random
import numpy as np
import math
import argparse



def set_seed(seed):
    """
    Set random seeds for reproducibility
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 0.5,
    last_epoch: int = -1,):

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

def get_model(config, device):
    """Get model based on config using factory function"""
    return get_model_by_name(config, device)

def get_loss_optimizer_scheduler(model, config, train_loader, device):
    """Get loss function, optimizer and scheduler based on config"""
    loss_type = config.wandb.hyperparameters.get("loss_function", "MSE")
    if loss_type == "MSE":
        criterion = torch.nn.MSELoss()
    elif loss_type == "Huber":
        delta = config.wandb.hyperparameters.get("huber_delta", 0.1)
        criterion = torch.nn.HuberLoss(delta=delta)
    elif loss_type == "LMSE":
        criterion = LMSELoss()
    elif loss_type == "RMSLE":
        criterion = RMSLELoss()
    elif loss_type == "MassRatioLoss":
        criterion = MassRatioLoss()
    elif loss_type == "WMSE":
        weights = torch.tensor(config.wandb.hyperparameters.get("loss_w", (1.0,1.0,2.0,2.0)))
        weights = weights.to(device)
        criterion = WeightedMSELoss(weights)
    elif loss_type == "L1Loss":
        criterion = torch.nn.L1Loss()
    elif loss_type == "SmoothL1":
        criterion = torch.nn.SmoothL1Loss()
    else:
        raise ValueError(f"Unknown loss function: {loss_type}")

    optimizer_type = config.wandb.hyperparameters.get("optimizer", "Adam")
    lr = config.wandb.hyperparameters.get("lr", 0.0001)

    if optimizer_type == "Adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    elif optimizer_type == "SGD":
        momentum = config.wandb.hyperparameters.get("momentum", 0.9)
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    elif optimizer_type == "AdamW":
        weight_decay = config.wandb.hyperparameters.get("weight_decay", 0.01)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_type}")

    scheduler_type = config.wandb.hyperparameters.get("scheduler", None)
    scheduler = None 

    if scheduler_type == "Exponential":
        gamma = config.wandb.hyperparameters.get("scheduler_gamma", 0.9)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
    elif scheduler_type == "StepLR":
        step_size = config.wandb.hyperparameters.get("scheduler_step_size", 10)
        gamma = config.wandb.hyperparameters.get("scheduler_gamma", 0.9)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    elif scheduler_type == "ReduceLROnPlateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=False)
    elif scheduler_type == "CosineWithWarmup":
        warmup_ratio = config.wandb.hyperparameters.get("warmup_ratio", 0.1)
        steps_per_epoch = len(train_loader)
        total_steps = steps_per_epoch * config.wandb.hyperparameters.get("epochs", 50)
        if total_steps is None:
            raise ValueError("total_steps must be calculated for CosineWithWarmup scheduler")
        warmup_steps = int(total_steps * warmup_ratio)
        scheduler = get_cosine_schedule_with_warmup(optimizer = optimizer, num_warmup_steps = warmup_steps, num_training_steps = total_steps)

    return criterion, optimizer, scheduler, scheduler_type


def _check_gradients(model):
    """
    Check if model gradients contain NaN or are exploding
    """
    has_nan = False
    has_large = False
    for name, param in model.named_parameters():
        if param.grad is not None:
            if torch.isnan(param.grad).any():
                has_nan = True
            if torch.abs(param.grad).max() > 100:
                has_large = True
    return has_nan, has_large

def _train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scheduler_type, accumulation_steps, device):
    model.train()
    running_train_loss = 0.0
    
    optimizer.zero_grad()
    
    for batch_idx, batch_data in enumerate(train_loader):
        inputs, mask, targets = batch_data
        inputs = inputs.to(device)
        targets = targets.to(device)
        mask = mask.to(device)

        outputs = model(inputs, mask)
        loss = criterion(outputs, targets)
        
        loss = loss / accumulation_steps
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
            _check_gradients(model)
            optimizer.step()
            optimizer.zero_grad()

        if scheduler_type == "CosineWithWarmup":
            scheduler.step()

        running_train_loss += loss.item() * accumulation_steps * inputs.size(0)

    avg_train_loss = running_train_loss / len(train_loader.dataset)
    return avg_train_loss

def _validate_one_epoch(model, val_loader, criterion, device):
    model.eval()
    running_val_loss = 0.0

    with torch.no_grad():
        for batch_idx, batch_data in enumerate(val_loader):
            inputs, mask, targets = batch_data
            inputs = inputs.to(device)
            targets = targets.to(device)
            mask = mask.to(device)

            outputs = model(inputs, mask)
            loss = criterion(outputs, targets)
            
            running_val_loss += loss.item() * inputs.size(0)

    avg_val_loss = running_val_loss / len(val_loader.dataset)
    return avg_val_loss

def load_data_and_create_loaders(config: Config):
    """
    Load dataset and create data loaders based on config.dataset parameters.
    """
    print("Loading dataset for Optuna study...")
    try:
        train, train_masks, val, val_masks, test, test_masks, y_train, y_val, y_test, scaler2 = get_dataset(config.dataset, config.dataset.val_path, config.dataset.test_path)
        train_loader, val_loader, test_loader = get_loaders(
            config.dataset, train, train_masks, val, val_masks, y_train, y_val, False, test, test_masks, y_test
        )
        print(f"Dataset loaded. Train loader size: {len(train_loader)}, Val loader size: {len(val_loader)}")
        return train_loader, val_loader, scaler2
    except Exception as e:
        print(f"Error loading dataset: {str(e)}")
        raise

def objective(trial: optuna.trial.Trial, train_loader: torch.utils.data.DataLoader, val_loader: torch.utils.data.DataLoader, initial_config_for_dataset: Config):
    """
    Objective function for Optuna.
    This function suggests hyperparameters, trains the model, and returns the validation loss.
    """
    config = get_default_config()
    config.dataset = initial_config_for_dataset.dataset
    config.wandb.hyperparameters["batch_size"] = config.dataset.batch_size


    # Learning parameters ------------------------------------------------------------------------------------------------------------
    config.wandb.hyperparameters["lr"] = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
    config.wandb.hyperparameters["optimizer"] = trial.suggest_categorical("optimizer", ["AdamW"])
    if config.wandb.hyperparameters["optimizer"] == "AdamW":
        config.wandb.hyperparameters["weight_decay"] = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
    
    config.wandb.hyperparameters["scheduler"] = trial.suggest_categorical(
        "scheduler", ["CosineWithWarmup"]
    )
    if config.wandb.hyperparameters["scheduler"] == "CosineWithWarmup":
        config.wandb.hyperparameters["warmup_ratio"] = trial.suggest_categorical("warmup_ratio", [0.1,0.2,0.05])

    # General training parameters ---------------------------------------------------------------------------------------------------
    config.wandb.hyperparameters["epochs"] = 120
    config.wandb.hyperparameters["early_stopping_patience"] = 30

    # InceptionTimeNetwork ----------------------------------------------------------------------------------------------------------
    config.wandb.hyperparameters["initial_features"] = trial.suggest_categorical("initial_features", [32, 64, 96])
    config.wandb.hyperparameters["num_blocks"] = trial.suggest_int("num_blocks", 2, 4)
    config.wandb.hyperparameters["modules_per_block"] = trial.suggest_int("modules_per_block", 2, 4)
    config.wandb.hyperparameters["bottleneck_channels_module"] = trial.suggest_categorical("bottleneck_channels_module", [16, 32, 48])
    
    config.wandb.hyperparameters["kernel_sizes_module"] = trial.suggest_categorical(
          "kernel_sizes_module", 
          [
            (10, 20, 40), 
            (5, 10, 20),  
            (3, 7, 15),   
          ])
    
    num_blocks = config.wandb.hyperparameters["num_blocks"] 

    filters_per_branch_raw = []
    available_filters_values = [32, 48, 64] 
    for i in range(num_blocks):
        filter_index = trial.suggest_categorical(f"filters_per_branch_block_{i}_index", list(range(len(available_filters_values))))
        filters_per_branch_raw.append(available_filters_values[filter_index])


    filters_per_branch_sorted = sorted(filters_per_branch_raw)
    config.wandb.hyperparameters["filters_per_branch_module"] = filters_per_branch_sorted

    config.wandb.hyperparameters["downsample_stride"] = 2
    config.wandb.hyperparameters["downsample_kernel"] = 2


    # Transformer ------------------------------------------------------------------------------------------------------------------
    config.wandb.hyperparameters["d_model"] = trial.suggest_categorical("d_model", [128, 256, 384, 512])
    config.wandb.hyperparameters["n_heads"] = trial.suggest_categorical("n_heads", [2, 4, 8, 12])
    config.wandb.hyperparameters["num_layers"] = trial.suggest_int("num_layers", 3, 8)
    config.wandb.hyperparameters["dim_feedforward"] = trial.suggest_categorical("dim_feedforward", [512, 1024, 2048])
    config.wandb.hyperparameters["dropout"] = trial.suggest_float("dropout", 0.05, 0.4)

    num_hidden_layers = trial.suggest_int("num_hidden_layers_mass_head", 0, 2)
    hidden_dims_mass_head = []
    if num_hidden_layers > 0:
        for i in range(num_hidden_layers):
            hidden_dims_mass_head.append(trial.suggest_categorical(f"hidden_dim_mass_head_{i}", [64, 128, 256]))
    config.wandb.hyperparameters["hidden_dims"] = hidden_dims_mass_head


    print(f"--- Optuna Trial {trial.number} ---")

    set_seed(config.dataset.seed + trial.number) 

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try: 
        model = get_model(config, device)
        criterion, optimizer, scheduler, scheduler_type = get_loss_optimizer_scheduler(model, config, train_loader, device)

        ## For pretrained model, not use for now!!!!
        if config.dataset.pretrained:
            pretrained_weights_path = config.dataset.pretrained_model_path
            if os.path.exists(pretrained_weights_path):
                pretrained_shared_weights = torch.load(pretrained_weights_path, map_location=device, weights_only=True)
                try:
                    model.feature_extractor.load_state_dict(pretrained_shared_weights['feature_extractor'])
                    model.projection.load_state_dict(pretrained_shared_weights['projection'])
                    model.transformer_encoder.load_state_dict(pretrained_shared_weights['transformer_encoder'])
                    if 'pos_encoder.pe' in pretrained_shared_weights:
                        pos_encoder_state_dict = model.pos_encoder.state_dict()
                        if 'pe' in pos_encoder_state_dict:
                            pos_encoder_state_dict['pe'] = pretrained_shared_weights['pos_encoder.pe']
                            model.pos_encoder.load_state_dict(pos_encoder_state_dict)
                except Exception as e:
                    print(f"Error loading pretrained weights: {e}. Proceeding without them.")

        model.to(device)

        best_val_loss = float('inf')
        epochs_no_improvement = 0

        for epoch in range(config.wandb.hyperparameters["epochs"]):

            avg_train_loss = _train_one_epoch(
                model, train_loader, criterion, optimizer, scheduler, scheduler_type,
                config.wandb.hyperparameters["accumulation_steps"], device
            )

            avg_val_loss = _validate_one_epoch(model, val_loader, criterion, device)
            
            if scheduler and scheduler_type != "CosineWithWarmup" and scheduler_type != "ReduceLROnPlateau":
                scheduler.step()

            if scheduler and scheduler_type == "ReduceLROnPlateau":
                scheduler.step(avg_val_loss)

            trial.report(avg_val_loss, epoch)

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                epochs_no_improvement = 0
                trial.set_user_attr("best_config_hyperparameters", config.wandb.hyperparameters)
            else:
                epochs_no_improvement += 1
                if epochs_no_improvement >= config.wandb.hyperparameters["early_stopping_patience"]:
                    break
            
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        return best_val_loss

    except torch.cuda.OutOfMemoryError as e: 
        print(f"CUDA Out of Memory error in Trial {trial.number}: {e}")
        if device.type == 'cuda':
            torch.cuda.empty_cache() 
        raise optuna.exceptions.TrialPruned(f"Trial pruned due to CUDA Out of Memory: {e}")
    except Exception as e: 
        error_message = f"An unexpected error occurred: {type(e).__name__}: {e}"
        print(f"Trial {trial.number} failed: {error_message}")
        raise optuna.exceptions.TrialPruned(f"Trial pruned due to unexpected error: {e}")


def main():
    parser = argparse.ArgumentParser(description='Run Optuna hyperparameter search')
    parser.add_argument('--n_trials', type=int, default=500, help='Number of Optuna trials')
    parser.add_argument('--study_name', type=str, default='transformer_hp_search_snr10', help='Name of the Optuna study')
    parser.add_argument('--storage', type=str, default='sqlite:///db_hp.sqlite3SNR10', help='Optuna study storage URL (e.g., sqlite:///db.sqlite3)')
    args = parser.parse_args()

    optuna_output_dir = "optuna_experiments"
    os.makedirs(optuna_output_dir, exist_ok=True)

    initial_config_for_dataset = get_default_config()
    initial_config_for_dataset.dataset.batch_size = 128 
    initial_config_for_dataset.dataset.simGWpath = 'SNR_10_subsets/train_20000.h5' # train
    initial_config_for_dataset.val_path = 'SNR_10_splits/val.h5' # validation
    initial_config_for_dataset.test_path = 'SNR_10_splits/test.h5'  # test split, however this split is not used for tuning, it is here only to get correct loaders from dataset.py


    train_loader, val_loader, scaler2 = load_data_and_create_loaders(initial_config_for_dataset)

    study = optuna.create_study(
        direction="minimize",
        study_name=args.study_name,
        storage=args.storage,
        load_if_exists=True 
    )

    print(f"Starting Optuna study: {study.study_name} with {args.n_trials} trials.")
    print(f"Save directory of the study: {args.storage}")

    objective_with_data = partial(objective, 
                                  train_loader=train_loader, 
                                  val_loader=val_loader, 
                                  initial_config_for_dataset=initial_config_for_dataset)


    study.optimize(objective_with_data, n_trials=args.n_trials, show_progress_bar=True)

    print("\n--- Hyperparameter search complete ---")
    print(f"Number of finished trials: {len(study.trials)}")
    print(f"Best study trial:")
    trial = study.best_trial 

    print(f"  Best val loss: {trial.value}")
    print(f"  Parameters: ")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")

    best_config_path = os.path.join(optuna_output_dir, "best_model_config.json")
    
    best_hyperparameters_for_save = trial.user_attrs.get("best_config_hyperparameters", trial.params)

    best_config = get_default_config()
    best_config.dataset = initial_config_for_dataset.dataset 
    best_config.wandb.hyperparameters.update(best_hyperparameters_for_save)
    best_config.experiment_name = f"best_optuna_run_{study.study_name}"

    if "kernel_sizes_module" in best_config.wandb.hyperparameters:
        if isinstance(best_config.wandb.hyperparameters["kernel_sizes_module"], tuple):
            best_config.wandb.hyperparameters["kernel_sizes_module"] = list(best_config.wandb.hyperparameters["kernel_sizes_module"])

    if "project" in best_config.wandb.hyperparameters:
        del best_config.wandb.hyperparameters["project"]
    if "entity" in best_config.wandb.hyperparameters:
        del best_config.wandb.hyperparameters["entity"]

    best_config.save_json(best_config_path)
    print(f"Best configuration was saved to {best_config_path}")


if __name__ == "__main__":
    main()
