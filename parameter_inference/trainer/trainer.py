from library import *
#----------------------------------------------------------#
import os
import torch
import numpy as np
import wandb
from typing import Optional, Dict, Any, List, Tuple, Callable
#----------------------------------------------------------#
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from torch.utils.data import DataLoader
from tqdm import tqdm
#----------------------------------------------------------#
from sklearn.metrics import r2_score, mean_absolute_error
import time
import aquarel #for plots
import pandas as pd
from aquarel import load_theme
from scipy.stats import binned_statistic_2d
import json
from utils.common import autocast_context
from utils.distributed import barrier, reduce_sum_tensor, unwrap_model

class Trainer:
    """
    Trainer class for experiments. The trainer contains training and evaluating scripts.
    """
    def __init__(
        self,
        model: torch.nn.Module,
        criterion: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        scheduler_type: Optional[str] = None,
        train_loader: Optional[DataLoader] = None,
        val_loader: Optional[DataLoader] = None,
        test_loader: Optional[DataLoader] = None,
        num_epochs: int = 100,
        save_dir: str = 'experiments/default',
        scaler_y: Optional[Any] = None,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        early_stopping_patience: Optional[int] = 5,
        accumulation_steps: int = 1,
        target_names: Optional[List[str]] = None,
        use_wandb: bool = True,
        log_interval: int = 10,
        custom_metrics: Optional[Dict[str, Callable]] = None,
        wandb_config: Optional[Dict[str, Any]] = None,
        distributed: bool = False,
        rank: int = 0,
        world_size: int = 1,
        config=None
    ):
        """
        Initialize the Trainer class.

        Args:
            model: The neural network model
            criterion: Loss function
            optimizer: Optimizer algorithm
            scheduler: Learning rate scheduler (optional)
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data
            test_loader: DataLoader for test data
            num_epochs: Maximum number of training epochs
            save_dir: Directory to save model checkpoints and results
            scaler_y: Scaler for inverse transforming target values
            device: Device to run on ('cuda' or 'cpu')
            early_stopping_patience: Number of epochs with no improvement before stopping
            accumulation_steps: Number of batches to accumulate gradients over
            target_names: List of target names for metrics and visualization
            use_wandb: Whether to use Weights & Biases for logging
            log_interval: Number of batches between logging
            custom_metrics: Dictionary of custom metric functions
            wandb_config: Additional configuration to log to wandb
        """
        
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scheduler_type = scheduler_type
        
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        
        self.num_epochs = num_epochs
        self.early_stopping_patience = early_stopping_patience
        self.accumulation_steps = accumulation_steps
        self.device = device
        self.mae_criterion = torch.nn.L1Loss() # for calculating MAE inside the training loop and validation loop (better for tensors)
        
        self.best_val_loss = float('inf')
        self.epoch_no_improvement = 0
        self.train_example_ct = 0
        self.val_example_ct = 0
        self.global_example_ct = 0
        
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        
        self.scaler_y = scaler_y
        
        if test_loader is not None and hasattr(test_loader.dataset, 'tensors'):
            target_dim = test_loader.dataset.tensors[2].shape[1] if len(test_loader.dataset.tensors[2].shape) > 1 else 1
        else:
            target_dim = 1
            
        if target_names is None:
            self.target_names = [f'target{i+1}' for i in range(target_dim)]
        else:
            self.target_names = target_names
        
        self.use_wandb = use_wandb
        self.log_interval = log_interval
        self.wandb_config = wandb_config
        self.distributed = distributed
        self.rank = rank
        self.world_size = world_size
        self.is_main_process = rank == 0
        self.config = config
        self.performance = getattr(config, "performance", None)
        self.non_blocking_transfer = bool(getattr(self.performance, "non_blocking_transfer", False))
        self.zero_grad_set_to_none = bool(getattr(self.performance, "zero_grad_set_to_none", False))
        self.gradient_debug = bool(getattr(self.performance, "gradient_debug", False))
        
        self.custom_metrics = custom_metrics or {}
        
        self._print_config_summary()

    def _print_config_summary(self):     
        """
        Print a summary of the trainer configuration
        """
        print("\n" + "="*50)
        print("TRAINER CONFIGURATION")
        print("="*50)
        print(f"Model: {self.model.__class__.__name__}")
        print(f"Criterion: {self.criterion.__class__.__name__}")
        print(f"Optimizer: {self.optimizer.__class__.__name__}")
        print(f"Scheduler: {self.scheduler.__class__.__name__ if self.scheduler else 'None'}")
        print(f"Device: {self.device}")
        print(f"Epochs: {self.num_epochs}")
        print(f"Early stopping patience: {self.early_stopping_patience}")
        print(f"Gradient accumulation steps: {self.accumulation_steps}")
        print(f"Target names: {self.target_names}")
        if self.train_loader:
            print(f"Training examples: {len(self.train_loader.dataset)}")
        if self.val_loader:
            print(f"Validation examples: {len(self.val_loader.dataset)}")
        if self.test_loader:
            print(f"Test examples: {len(self.test_loader.dataset)}")
        print("="*50 + "\n")

    def train(self, resume_training: bool = False) -> pd.DataFrame:
        """
        Train the model with logging, checkpointing, and optional resumption.

        Args:
            resume_training: Whether to resume from the last checkpoint.

        Returns:
            Pandas DataFrame containing the full training history.
        """
        if self.train_loader is None or self.val_loader is None:
            raise ValueError("Training and validation data loaders must be provided for training")

        log_file_path = os.path.join(self.save_dir, 'training_log.csv')
        best_checkpoint_info_path = os.path.join(self.save_dir, 'best_checkpoint_info.json')
        
        start_epoch = 0
        
        if (not resume_training or not os.path.exists(log_file_path)) and self.is_main_process:
            log_df = pd.DataFrame(columns=['epoch', 'train_loss', 'val_loss', 'learning_rate', 'epoch_duration_sec'])
            log_df.to_csv(log_file_path, index=False)
            self.best_val_loss = float('inf')
            best_epoch = 0
        else:
            if resume_training:
                print(f"Resuming training, loading log from {log_file_path}")
                checkpoint_path = os.path.join(self.save_dir, 'last_checkpoint.pth')
                if os.path.exists(checkpoint_path):
                     start_epoch = self._load_checkpoint(checkpoint_path)
                     print(f"Resumed training from epoch {start_epoch}. Best validation loss so far: {self.best_val_loss:.4f}")

        barrier()

        if self.use_wandb:
            wandb.watch(self.model, self.criterion, log='all', log_freq=self.log_interval)
        
        start_time = time.time()
        
        for epoch in range(start_epoch, self.num_epochs):
            epoch_start_time = time.time()

            train_sampler = getattr(self.train_loader, "sampler", None)
            if hasattr(train_sampler, "set_epoch"):
                train_sampler.set_epoch(epoch)
            
            train_loss = self._train_one_epoch(epoch)
            val_loss = self._validate_one_epoch(epoch)
            
            epoch_time = time.time() - epoch_start_time
            current_lr = self.optimizer.param_groups[0]['lr']
            
            epoch_results = {
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'learning_rate': current_lr,
                'epoch_duration_sec': epoch_time
            }
            if self.is_main_process:
                pd.DataFrame([epoch_results]).to_csv(log_file_path, mode='a', header=False, index=False)

            if self.scheduler:
                if self.scheduler_type == "ReduceLROnPlateau":
                    self.scheduler.step(val_loss)
                elif self.scheduler_type != "CosineWithWarmup":
                    self.scheduler.step()
            
            print(f'Epoch {epoch + 1}/{self.num_epochs} - {epoch_time:.1f}s - '
                  f'Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, LR: {current_lr:.6f}')
            
            is_best = val_loss < self.best_val_loss
            self._save_checkpoint(epoch, train_loss, val_loss, is_best=is_best)
            
            if is_best:
                print(f'New best model found! Val Loss improved from {self.best_val_loss:.4f} to {val_loss:.4f}.')
                self.best_val_loss = val_loss
                self.epoch_no_improvement = 0
                
                if self.is_main_process:
                    best_info = {'best_epoch': epoch + 1, 'best_val_loss': self.best_val_loss}
                    with open(best_checkpoint_info_path, 'w') as f:
                        json.dump(best_info, f, indent=4)
                    print(f"Saved best epoch info to {best_checkpoint_info_path}")

            else:
                self.epoch_no_improvement += 1
                if self.early_stopping_patience and self.epoch_no_improvement >= self.early_stopping_patience:
                    print(f'Early stopping triggered. No improvement for {self.early_stopping_patience} epochs.')
                    break
        
        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time / 3600:.2f} hours")
        
        final_history_df = pd.read_csv(log_file_path) if self.is_main_process else pd.DataFrame()
        return final_history_df

    def test(self, mc_dropout_enabled=True, num_mc_samples=100, test_loader = False, output_dir=None) -> Dict[str, float]:
        """
        Test the model on the test dataset and compute metrics.
        Uses MC Dropout: N passes -> Inverse Scale ALL N samples -> Calc Mean/Std.

        Args:
            mc_dropout_enabled (bool): Whether to enable MC Dropout.
            num_mc_samples (int): Number of forward passes for MC Dropout.
            test_loader (bool): Indicator wheter evaluate model on validation or test DataLoader.
            output_dir (str): Optional string that would specify the output directory where the evaluation results would be stored. If the output_dir is not provided, the folder 'experiments/experiment_name/' is used

        Returns:
            Dictionary containing test metrics including uncertainty estimates.
        """

        theme = load_theme('scientific')
        theme.apply()
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
        })


        if self.test_loader is None:
            raise ValueError("Test data loader must be provided for testing")

        if test_loader is False:
            self.test_loader = self.val_loader

        if output_dir is None:
            output_dir = self.save_dir
        os.makedirs(output_dir, exist_ok = True)
        print(f"Test results will be saved to: {output_dir}")

        best_model_path = os.path.join(self.save_dir, 'best.pth')
        if os.path.exists(best_model_path):
            print(f"Loading best model from {best_model_path} for testing...")
            best_state_dict = torch.load(best_model_path, map_location=self.device, weights_only=True)
            unwrap_model(self.model).load_state_dict(best_state_dict)
        else:
            print(f"Best model checkpoint not found: {best_model_path}. Using current model state.")

        self.model.to(self.device)

        
        if mc_dropout_enabled:
            print(f"Running test with MC Dropout enabled ({num_mc_samples} samples)...")
            self.model.train()
            for module in self.model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm): # keep BatchNorm/SyncBatchNorm in eval mode
                    module.eval()
        else:
            print("Running test in standard evaluation mode...")
            self.model.eval()
       

        all_targets_inv = []
        all_original_inputs_list = []      
        all_mean_predictions_inv = [] 
        all_std_predictions_inv = []
        all_percentage_uncertainties_inv = []
        all_batched_mc_outputs_inv = [] if mc_dropout_enabled else None

        test_loss = 0.0 # SCALED SPACE (if scaler is used)

        total_mc_sampling_time = 0.0

        with torch.no_grad():
            for batch_data in tqdm(self.test_loader, desc="Testing"):

                inputs, masks, targets_scaled = batch_data
                batch_size = inputs.size(0)
                inputs = inputs.to(self.device, non_blocking=self.non_blocking_transfer)
                masks = masks.to(self.device, non_blocking=self.non_blocking_transfer)
                model_input = inputs
                targets_scaled = targets_scaled.to(self.device, non_blocking=self.non_blocking_transfer)
                all_original_inputs_list.append(inputs.cpu().numpy().copy()) # Store a copy


                transformer_mask = masks

                # if 1D targets (only for testing purposes)
                if len(targets_scaled.shape) == 1 or (len(targets_scaled.shape) == 2 and targets_scaled.shape[1] == 1):
                    targets_scaled = targets_scaled.unsqueeze(1)


                if mc_dropout_enabled:

                    start_mc_time = time.time()

                    mc_outputs_scaled_batch = []
                    for _ in range(num_mc_samples):
                        with autocast_context(self.config, self.device):
                            outputs_scaled = self.model(model_input, src_key_padding_mask=transformer_mask)
                        mc_outputs_scaled_batch.append(outputs_scaled)

                    total_mc_sampling_time += time.time() - start_mc_time

                    mc_outputs_scaled_tensor = torch.stack(mc_outputs_scaled_batch)

                    mean_outputs_scaled = torch.mean(mc_outputs_scaled_tensor, dim=0) # use mean for test calculation
                    loss = self.criterion(mean_outputs_scaled, targets_scaled)
                    mc_outputs_scaled_np = mc_outputs_scaled_tensor.detach().float().cpu().numpy() # [N, B, num_params]
                    n_samples_mc, bs, n_params = mc_outputs_scaled_np.shape
                    mc_outputs_scaled_flat = mc_outputs_scaled_np.reshape(-1, n_params)

                    if self.scaler_y is not None:
                        mc_outputs_inv_flat = self.scaler_y.inverse_transform(mc_outputs_scaled_flat)
                    else:
                        mc_outputs_inv_flat = mc_outputs_scaled_flat

                    # reshape back: [N, B, num_params]
                    mc_outputs_inv_tensor_np = mc_outputs_inv_flat.reshape(n_samples_mc, bs, n_params)
                    if all_batched_mc_outputs_inv is not None:
                        all_batched_mc_outputs_inv.append(mc_outputs_inv_tensor_np)

                    mean_predictions_inv = np.mean(mc_outputs_inv_tensor_np, axis=0)
                    std_predictions_inv = np.std(mc_outputs_inv_tensor_np, axis=0, ddof=1)
                    abs_mean_predictions_inv = np.abs(mean_predictions_inv)
                    safe_denominator = np.maximum(abs_mean_predictions_inv, 1e-8)
                    relative_uncertainty_inv = std_predictions_inv / safe_denominator
                    percentage_uncertainty_inv = relative_uncertainty_inv * 100

                else: 

                    with autocast_context(self.config, self.device):
                        outputs_scaled = self.model(model_input, src_key_padding_mask=transformer_mask)
                        loss = self.criterion(outputs_scaled, targets_scaled)

                    outputs_scaled_np = outputs_scaled.detach().float().cpu().numpy()

                    if self.scaler_y is not None:
                         mean_predictions_inv = self.scaler_y.inverse_transform(outputs_scaled_np)
                    else:
                         mean_predictions_inv = outputs_scaled_np

                    std_predictions_inv = np.zeros_like(mean_predictions_inv)
                    percentage_uncertainty_inv = np.zeros_like(mean_predictions_inv) 

                test_loss += loss.item() * batch_size

                targets_scaled_np = targets_scaled.detach().cpu().numpy()
                if self.scaler_y is not None:
                    targets_inv = self.scaler_y.inverse_transform(targets_scaled_np)
                else:
                    targets_inv = targets_scaled_np

                all_targets_inv.append(targets_inv)
                all_mean_predictions_inv.append(mean_predictions_inv)
                all_std_predictions_inv.append(std_predictions_inv)
                all_percentage_uncertainties_inv.append(percentage_uncertainty_inv)
                all_mc_samples_for_all_targets = None
                if mc_dropout_enabled and all_batched_mc_outputs_inv:
                    all_mc_samples_for_all_targets = np.concatenate(all_batched_mc_outputs_inv, axis=1)

        test_loss /= len(self.test_loader.dataset)
        print(f'Test Loss (based on mean pred in scaled space): {test_loss:.4f}')

        if mc_dropout_enabled:
            num_test_samples = len(self.test_loader.dataset)
            avg_time_per_sample = total_mc_sampling_time / num_test_samples if num_test_samples > 0 else 0
            print(f"\n--- MC Dropout Timing Analysis ---")
            print(f"Total time for {num_mc_samples} forward passes per sample: {total_mc_sampling_time:.2f} seconds")
            print(f"Average time per test sample: {avg_time_per_sample * 1000:.2f} ms")

        if all_mc_samples_for_all_targets is not None and all_mc_samples_for_all_targets.size > 0:
            mc_samples_filepath = os.path.join(output_dir, 'all_mc_samples_for_all_targets.npy')
            try:
                np.save(mc_samples_filepath, all_mc_samples_for_all_targets)
                print(f"\nSuccessfully saved all MC samples to: {mc_samples_filepath}")
                print(f"Shape of saved MC samples: {all_mc_samples_for_all_targets.shape}")
            except Exception as e:
                print(f"Error saving MC samples: {e}")
        elif mc_dropout_enabled:
            print("\nMC Dropout was enabled, but no MC samples were generated or concatenated to save.")

        all_original_inputs = np.concatenate(all_original_inputs_list, axis=0) if all_original_inputs_list else np.array([])
        all_targets = np.vstack(all_targets_inv)
        all_predictions = np.vstack(all_mean_predictions_inv) 
        all_uncertainties = np.vstack(all_std_predictions_inv)
        all_percentage_uncertainties = np.vstack(all_percentage_uncertainties_inv)

        results = {'test_loss': test_loss}

        if mc_dropout_enabled:
            results['total_mc_sampling_time_sec'] = total_mc_sampling_time
            results['avg_mc_time_per_sample_ms'] = avg_time_per_sample * 1000

        for i, target_name in enumerate(self.target_names):
             if i < all_targets.shape[1]:

                 target_true = all_targets[:, i]
                 target_pred = all_predictions[:, i]
                 target_uncertainty = all_uncertainties[:, i]

                 mae = mean_absolute_error(target_true, target_pred)
                 r2 = r2_score(target_true, target_pred)
                 safe_true = np.where(np.abs(target_true) < 1e-7, 1e-7, target_true)
                 mape = np.mean(np.abs((target_true - target_pred) / safe_true)) * 100
                 residuals = target_pred - target_true

                 lower_bound = np.percentile(residuals, 5)  
                 upper_bound = np.percentile(residuals, 95) 
                 sigma_90_width = upper_bound - lower_bound
            
                 results[f'{target_name}_residuals_5th_percentile'] = lower_bound
                 results[f'{target_name}_residuals_95th_percentile'] = upper_bound
                 results[f'{target_name}_sigma_90_width'] = sigma_90_width

                 mean_uncertainty = np.mean(target_uncertainty)
                 target_perc_uncertainty = all_percentage_uncertainties[:, i]
                 mean_perc_uncertainty = np.mean(target_perc_uncertainty)
                 median_perc_uncertainty = np.median(target_perc_uncertainty)

                 results[f'{target_name}_mae'] = mae
                 results[f'{target_name}_r2'] = r2
                 results[f'{target_name}_mape'] = mape
                 results[f'{target_name}_mean_uncertainty'] = mean_uncertainty
                 results[f'{target_name}_mean_perc_uncertainty'] = mean_perc_uncertainty
                 results[f'{target_name}_median_perc_uncertainty'] = median_perc_uncertainty

                 current_target_mc_samples = None
                 if all_mc_samples_for_all_targets is not None:
                    current_target_mc_samples = all_mc_samples_for_all_targets[:, :, i]
                 
                 fig_comp = self._plot_pred_true(target_true, target_pred, target_uncertainty, target_name, current_target_mc_samples)

                 
                 plt.figure(fig_comp.number); plt.tight_layout(); plt.savefig(os.path.join(output_dir, f'{target_name}_comparison_with_uncertainty.pdf'), bbox_inches='tight', pad_inches=0.1); plt.close(fig_comp)


                 if self.use_wandb:
                     metric_dict = {
                         f"{target_name}_mae": mae, f"{target_name}_r2": r2, f"{target_name}_mape": mape,
                         f"{target_name}_mean_uncertainty": mean_uncertainty,
                         f"{target_name}_mean_perc_uncertainty": mean_perc_uncertainty,
                         f"{target_name}_median_perc_uncertainty": median_perc_uncertainty,
                         f"{target_name}_comparison_with_uncertainty": wandb.Image(fig_comp),
                     }
                     wandb.log(metric_dict, commit=False)

                 print(f"{target_name} Metrics:")
                 print(f"  MAE: {mae:.4f}")
                 print(f"  R²: {r2:.4f}")
                 print(f"  MAPE: {mape:.2f}%")
                 print(f"  Mean Uncertainty (StdDev): {mean_uncertainty:.4f}")
                 print(f"  Mean Pct Uncertainty: {mean_perc_uncertainty:.2f}%")
                 print(f"  Median Pct Uncertainty: {median_perc_uncertainty:.2f}%")

        raw_arrays_path = os.path.join(output_dir, 'test_outputs_raw.npz')
        np.savez(
            raw_arrays_path,
            targets=all_targets,
            predictions=all_predictions,
            uncertainties=all_uncertainties
        )
        print(f"\nSaved raw targets, predictions, and uncertainties to: {raw_arrays_path}")

        overall_r2 = r2_score(all_targets, all_predictions)
        overall_mae = mean_absolute_error(all_targets, all_predictions)
        results['overall_r2'] = overall_r2
        results['overall_mae'] = overall_mae

        overall_mean_uncertainty = np.mean(all_uncertainties)
        results['overall_mean_uncertainty'] = overall_mean_uncertainty

        overall_mean_perc_uncertainty = np.mean(all_percentage_uncertainties)
        overall_median_perc_uncertainty = np.median(all_percentage_uncertainties)
        results['overall_mean_perc_uncertainty'] = overall_mean_perc_uncertainty
        results['overall_median_perc_uncertainty'] = overall_median_perc_uncertainty
        theme.apply_transforms()

        if self.use_wandb:
            wandb.log({
                "test_loss": test_loss, "overall_r2": overall_r2, "overall_mae": overall_mae,
                "overall_mean_uncertainty": overall_mean_uncertainty, "overall_mean_perc_uncertainty":overall_mean_perc_uncertainty, "overall_median_perc_uncertainty":overall_median_perc_uncertainty
            }, commit=True)

        self._save_results(results, output_dir)
        return results


    def _plot_pred_true(self, true, pred, uncertainty, title, mc_samples=None):
        """
        Plots predictions vs. true values. The function takes the aggregated prediction for each target value and plots it with uncertainty derived from MC dropouts.

        Args:
            true (array): Array of target values
            pred (array): Predictions
            uncertainty (array): Standard deviations from mc dropouts
            title (str): Title for the plot
            mc_samples (array): Optional array for plotting all of the monte carlo dropouts samples
        """
        
        point_color = '#0072B2' 
        error_bar_color = '#B2B2B2' 
        identity_line_color = 'black'

        fig, ax = plt.subplots(figsize=(10, 8))

        df = pd.DataFrame({'true': true, 'pred': pred, 'uncertainty': uncertainty})
        aggregated_data = df.groupby('true').agg(
            mean_pred=('pred', 'mean'),
            min_uncertainty=('uncertainty', 'min'),
            max_uncertainty=('uncertainty', 'max'),
        ).reset_index()
        
        symmetric_error = [
            aggregated_data['max_uncertainty'].values, 
            aggregated_data['max_uncertainty'].values
        ]


        ax.errorbar(aggregated_data['true'].values, 
                    aggregated_data['mean_pred'].values, 
                    yerr=symmetric_error,
                    fmt='none',
                    ecolor=error_bar_color, 
                    elinewidth=1.5, 
                    capsize=4, 
                    alpha=0.8, 
                    zorder=1)  

        ax.plot(aggregated_data['true'].values, 
                aggregated_data['mean_pred'].values,
                marker='D', 
                linestyle='None',
                color=point_color,
                markersize=6,
                alpha=0.9, 
                label='Mean Prediction ± Uncertainty', 
                zorder=2) 

        min_val_components = []
        max_val_components = []

        if true is not None and true.size > 0: 
            min_val_components.append(np.nanmin(true))
            max_val_components.append(np.nanmax(true))
        if pred is not None and pred.size > 0 :
            min_val_components.append(np.nanmin(pred))
            max_val_components.append(np.nanmax(pred))
        
        if not aggregated_data.empty:
            min_val_components.append(np.nanmin(aggregated_data['mean_pred'] - aggregated_data['max_uncertainty']))
            max_val_components.append(np.nanmax(aggregated_data['mean_pred'] + aggregated_data['max_uncertainty']))

        if mc_samples is not None and mc_samples.size > 0:
            min_val_components.append(np.nanmin(mc_samples))
            max_val_components.append(np.nanmax(mc_samples))
        
        min_val = np.nanmin(min_val_components) if min_val_components and np.any(np.isfinite(min_val_components)) else 0
        max_val = np.nanmax(max_val_components) if max_val_components and np.any(np.isfinite(max_val_components)) else 1
        
        if not (np.isfinite(min_val) and np.isfinite(max_val)) or min_val == max_val :
            min_val_fallback = np.nanmin(true) if true is not None and np.any(np.isfinite(true)) else 0
            max_val_fallback = np.nanmax(true) if true is not None and np.any(np.isfinite(true)) else 1
            if not (np.isfinite(min_val_fallback) and np.isfinite(max_val_fallback)):
                min_val_fallback = 0; max_val_fallback = 1
            min_val = min_val_fallback; max_val = max_val_fallback
            if min_val == max_val: min_val -= 0.5; max_val += 0.5
            print(f"Warning: Non-finite/zero-range plot limits in {title}. Adjusting to [{min_val}, {max_val}].")

        ax.plot([min_val, max_val], [min_val, max_val], 
                color=identity_line_color, 
                linestyle='--', 
                label='Target = Pred', 
                lw=1.5, 
                zorder=3)

        plot_range = max_val - min_val
        if plot_range > 1e-9:
            ax.set_xlim(min_val - 0.05 * plot_range, max_val + 0.05 * plot_range)
            ax.set_ylim(min_val - 0.05 * plot_range, max_val + 0.05 * plot_range)
        else: ax.set_xlim(min_val - 1, max_val + 1); ax.set_ylim(min_val - 1, max_val + 1)

        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        #ax.legend(by_label.values(), by_label.keys(), loc='lower right', frameon=True, facecolor='white', framealpha=0.7)
        
        ax.set_facecolor('white')
        ax.grid(True, linestyle='--', color='grey', alpha=0.3)
        
        plt.tight_layout()
        return fig

    def _save_checkpoint(self, epoch, train_loss, val_loss, is_best=False):
        """
        Save a checkpoint of the model.
        
        Args:
            epoch: Current epoch
            train_loss: Training loss
            val_loss: Validation loss
            is_best: Whether this is the best model so far
        """
        if not self.is_main_process:
            return

        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": unwrap_model(self.model).state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "best_val_loss": self.best_val_loss,
            "epoch_no_improvement": self.epoch_no_improvement,
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        
        torch.save(checkpoint, os.path.join(self.save_dir, 'last_checkpoint.pth'))
        
        if is_best:
            torch.save(unwrap_model(self.model).state_dict(), os.path.join(self.save_dir, 'best.pth'))
            torch.save(checkpoint, os.path.join(self.save_dir, 'best_checkpoint.pth'))

    def _load_checkpoint(self, checkpoint_path):
        """
        Load a checkpoint.
        
        Args:
            checkpoint_path: Path to the checkpoint file
            
        Returns:
            Start epoch for resuming training
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        unwrap_model(self.model).load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        if self.scheduler and checkpoint["scheduler_state_dict"]:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        self.best_val_loss = checkpoint["best_val_loss"]
        self.epoch_no_improvement = checkpoint["epoch_no_improvement"]
        
        return checkpoint["epoch"]

    def _save_results(self, results, output_dir = None):
        """
        Save test results to a file.
        
        Args:
            results: Dictionary of test results
        """
        import json

        if output_dir is None:
          output_dir = self.save_dir
        
        class NumpyEncoder(json.JSONEncoder):
            
            def default(self, obj):
                if isinstance(obj, (np.integer, np.int32, np.int64)):
                    return int(obj)
                elif isinstance(obj, (np.floating, np.float32, np.float64)):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return super(NumpyEncoder, self).default(obj)
        
        serializable_results = {}
        for key, value in results.items():
            if isinstance(value, (np.integer, np.int32, np.int64)):
                serializable_results[key] = int(value)
            elif isinstance(value, (np.floating, np.float32, np.float64)):
                serializable_results[key] = float(value)
            elif isinstance(value, np.ndarray):
                serializable_results[key] = value.tolist()
            else:
                serializable_results[key] = value
        
        results_file = os.path.join(output_dir, 'test_results.json')
        with open(results_file, 'w') as f:
            json.dump(serializable_results, f, indent=4, cls=NumpyEncoder)
        
        print(f"Test results saved to {results_file}")

    def _train_log(self, loss, mae, example_ct, epoch):
        """
        Log training metrics to wandb
        
        Args:
            loss: Current batch loss
            mae: Current batch MAE
            example_ct: Number of examples processed
            epoch: Current epoch
        """
        if self.use_wandb:
            current_lr = self.optimizer.param_groups[0]['lr']
            wandb.log({
                "epoch": epoch, 
                "train_loss": loss,
                "train_mae": mae,
                "learning_rate": current_lr
            }, step=self.global_example_ct)
        if self.is_main_process:
            print(f"Loss after {str(example_ct).zfill(5)} examples: {loss:.3f}, MAE: {mae:.3f}")

    def _validate_log(self, loss, mae, example_ct, epoch):
        """
        Log validation metrics to wandb
        
        Args:
            loss: Current batch loss
            mae: Current batch MAE
            example_ct: Number of examples processed
            epoch: Current epoch
        """
        if self.use_wandb:
            wandb.log({
                "epoch": epoch, 
                "val_loss": loss,
                "val_mae": mae
            }, step=self.global_example_ct)
        if self.is_main_process:
            print(f"Validation Loss after {str(example_ct).zfill(5)} examples: {loss:.3f}, MAE: {mae:.3f}")


    def _check_gradients(self):
        """
        Check if model gradients contain NaN or are exploding
        """
        has_nan = False
        has_large = False
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any():
                    print(f"NaN gradient detected in {name}")
                    has_nan = True
                if torch.abs(param.grad).max() > 100:
                    print(f"Large gradient in {name}: {torch.abs(param.grad).max().item():.4f}")
                    has_large = True
        return has_nan, has_large

    def _new_metric_accumulators(self, target_count):
        return (
            torch.zeros(target_count, dtype=torch.float64, device=self.device),
            torch.zeros(target_count, dtype=torch.float64, device=self.device),
            torch.zeros(target_count, dtype=torch.float64, device=self.device),
            torch.zeros(target_count, dtype=torch.float64, device=self.device),
            torch.zeros(target_count, dtype=torch.float64, device=self.device),
        )

    def _accumulate_regression_metrics(
        self,
        outputs,
        targets,
        target_count,
        mae_sums,
        ss_res_sums,
        y_sums,
        y_sq_sums,
        counts,
    ):
        if len(targets.shape) == 1:
            targets = targets.unsqueeze(1)
        if len(outputs.shape) == 1:
            outputs = outputs.unsqueeze(1)

        num_targets = min(target_count, outputs.shape[1], targets.shape[1])
        if num_targets <= 0:
            return

        outputs_f = outputs[:, :num_targets].detach().float()
        targets_f = targets[:, :num_targets].detach().float()
        diff = outputs_f - targets_f

        mae_sums[:num_targets] += diff.abs().sum(dim=0).to(dtype=torch.float64)
        ss_res_sums[:num_targets] += diff.square().sum(dim=0).to(dtype=torch.float64)
        y_sums[:num_targets] += targets_f.sum(dim=0).to(dtype=torch.float64)
        y_sq_sums[:num_targets] += targets_f.square().sum(dim=0).to(dtype=torch.float64)
        counts[:num_targets] += targets_f.shape[0]

    def _overall_mae_from_sums(self, mae_sums, counts) -> float:
        valid = counts > 0
        if not bool(valid.any().item()):
            return 0.0
        return float((mae_sums[valid].sum() / counts[valid].sum()).item())

    def _finalize_target_metrics(
        self,
        prefix: str,
        target_count: int,
        mae_sums,
        ss_res_sums,
        y_sums,
        y_sq_sums,
        counts,
    ):
        if self.distributed:
            mae_sums = reduce_sum_tensor(mae_sums, self.device)
            ss_res_sums = reduce_sum_tensor(ss_res_sums, self.device)
            y_sums = reduce_sum_tensor(y_sums, self.device)
            y_sq_sums = reduce_sum_tensor(y_sq_sums, self.device)
            counts = reduce_sum_tensor(counts, self.device)

        label = "Training" if prefix == "train" else "Validation"
        target_metrics = {}
        print(f"\n{label} metrics per target:")

        for i, target_name in enumerate(self.target_names):
            if i >= target_count:
                continue

            count = float(counts[i].item())
            avg_target_mae = float(mae_sums[i].item() / max(count, 1.0))

            if count > 1:
                ss_res = float(ss_res_sums[i].item())
                y_sum = float(y_sums[i].item())
                y_sq_sum = float(y_sq_sums[i].item())
                ss_tot = y_sq_sum - (y_sum * y_sum / count)
                if ss_tot > 0:
                    target_r2 = 1.0 - (ss_res / ss_tot)
                else:
                    target_r2 = 1.0 if ss_res == 0 else 0.0
            else:
                target_r2 = 0.0

            print(f"  {target_name}: MAE = {avg_target_mae:.4f}, R² = {target_r2:.4f}")
            target_metrics[f"{prefix}_{target_name}_mae"] = avg_target_mae
            target_metrics[f"{prefix}_{target_name}_r2"] = target_r2

        return target_metrics

    def _train_one_epoch(self, epoch):
        """
        Train one epoch with individual target metrics.

        Args:
            epoch: Current epoch number

        Returns:
            Average training loss for the epoch
        """
        self.model.train()
        running_train_loss = torch.zeros((), dtype=torch.float64, device=self.device)
        
        target_count = len(self.target_names)
        (
            running_train_mae_per_target,
            running_train_ss_res_per_target,
            running_train_y_sum_per_target,
            running_train_y_sq_sum_per_target,
            running_train_count_per_target,
        ) = self._new_metric_accumulators(target_count)

        epoch_example_ct = 0
        
        self.optimizer.zero_grad(set_to_none=self.zero_grad_set_to_none)

        local_sample_count = 0
        train_log_interval = max(1, self.log_interval)
        lr_log_interval = max(1, self.log_interval // 2)

        for batch_idx, batch_data in enumerate(tqdm(
            self.train_loader,
            desc=f'Epoch {epoch + 1}/{self.num_epochs} [Training]',
            disable=not self.is_main_process
        )):

            inputs, mask, targets = batch_data
            batch_size = inputs.size(0)
            inputs = inputs.to(self.device, non_blocking=self.non_blocking_transfer)
            model_input = inputs
            targets = targets.to(self.device, non_blocking=self.non_blocking_transfer)
            mask = mask.to(self.device, non_blocking=self.non_blocking_transfer)

            epoch_example_ct += batch_size
            local_sample_count += batch_size

            with autocast_context(self.config, self.device):
                outputs = self.model(model_input, mask)
                loss = self.criterion(outputs, targets)
            
            with torch.no_grad():
                self._accumulate_regression_metrics(
                    outputs,
                    targets,
                    target_count,
                    running_train_mae_per_target,
                    running_train_ss_res_per_target,
                    running_train_y_sum_per_target,
                    running_train_y_sq_sum_per_target,
                    running_train_count_per_target,
                )

            loss_for_backward = loss / self.accumulation_steps
            loss_for_backward.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            if (batch_idx + 1) % self.accumulation_steps == 0 or (batch_idx + 1) == len(self.train_loader):
                if self.gradient_debug:
                    self._check_gradients()
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=self.zero_grad_set_to_none)

            if self.scheduler_type == "CosineWithWarmup":
                self.scheduler.step()
                if (batch_idx + 1) % lr_log_interval == 0:
                    current_lr = self.optimizer.param_groups[0]['lr']
                    if self.use_wandb:
                        wandb.log({"batch_lr": current_lr}, step=self.global_example_ct)

            running_train_loss += loss.detach().to(dtype=torch.float64) * batch_size
            self.train_example_ct += batch_size
            self.global_example_ct += batch_size

            if (batch_idx + 1) % train_log_interval == 0:
                overall_mae = self._overall_mae_from_sums(
                    running_train_mae_per_target,
                    running_train_count_per_target,
                )
                self._train_log(float(loss.detach().float().item()), overall_mae, self.train_example_ct, epoch)

        if self.distributed:
            total_train_loss = reduce_sum_tensor(running_train_loss, self.device).item()
            total_train_count = reduce_sum_tensor(local_sample_count, self.device).item()
            avg_train_loss = total_train_loss / max(total_train_count, 1.0)
        else:
            total_train_count = local_sample_count
            avg_train_loss = running_train_loss.item() / max(total_train_count, 1.0)
        
        target_metrics = self._finalize_target_metrics(
            "train",
            target_count,
            running_train_mae_per_target,
            running_train_ss_res_per_target,
            running_train_y_sum_per_target,
            running_train_y_sq_sum_per_target,
            running_train_count_per_target,
        )
        
        if self.use_wandb:
            metrics_dict = {
                "epoch": epoch,
                "epoch_train_loss": avg_train_loss,
            }
            metrics_dict.update(target_metrics)
            wandb.log(metrics_dict, step=self.global_example_ct)
        
        return avg_train_loss


    def _validate_one_epoch(self, epoch):
        """
        Validate for one epoch with individual target metrics.

        Args:
            epoch: Current epoch number

        Returns:
            Average validation loss for the epoch
        """
        self.model.eval()
        running_val_loss = torch.zeros((), dtype=torch.float64, device=self.device)
        
        target_count = len(self.target_names)
        (
            running_val_mae_per_target,
            running_val_ss_res_per_target,
            running_val_y_sum_per_target,
            running_val_y_sq_sum_per_target,
            running_val_count_per_target,
        ) = self._new_metric_accumulators(target_count)

        epoch_example_ct = 0
        local_sample_count = 0
        val_log_interval = max(1, self.log_interval // 2)

        with torch.no_grad():
            for batch_idx, batch_data in enumerate(tqdm(
                self.val_loader,
                desc=f'Epoch {epoch + 1}/{self.num_epochs} [Validation]',
                disable=not self.is_main_process
            )):
                
                inputs, mask, targets = batch_data
                batch_size = inputs.size(0)
                inputs = inputs.to(self.device, non_blocking=self.non_blocking_transfer)
                model_input = inputs
                targets = targets.to(self.device, non_blocking=self.non_blocking_transfer)
                mask = mask.to(self.device, non_blocking=self.non_blocking_transfer)

                epoch_example_ct += batch_size
                local_sample_count += batch_size

                with autocast_context(self.config, self.device):
                    outputs = self.model(model_input, mask)
                    loss = self.criterion(outputs, targets)
                
                self._accumulate_regression_metrics(
                    outputs,
                    targets,
                    target_count,
                    running_val_mae_per_target,
                    running_val_ss_res_per_target,
                    running_val_y_sum_per_target,
                    running_val_y_sq_sum_per_target,
                    running_val_count_per_target,
                )

                running_val_loss += loss.detach().to(dtype=torch.float64) * batch_size
                self.val_example_ct += batch_size

                if (batch_idx + 1) % val_log_interval == 0:
                    overall_mae = self._overall_mae_from_sums(
                        running_val_mae_per_target,
                        running_val_count_per_target,
                    )
                    self._validate_log(float(loss.detach().float().item()), overall_mae, self.val_example_ct, epoch)

        if self.distributed:
            total_val_loss = reduce_sum_tensor(running_val_loss, self.device).item()
            total_val_count = reduce_sum_tensor(local_sample_count, self.device).item()
            avg_val_loss = total_val_loss / max(total_val_count, 1.0)
        else:
            total_val_count = local_sample_count
            avg_val_loss = running_val_loss.item() / max(total_val_count, 1.0)
        
        target_metrics = self._finalize_target_metrics(
            "val",
            target_count,
            running_val_mae_per_target,
            running_val_ss_res_per_target,
            running_val_y_sum_per_target,
            running_val_y_sq_sum_per_target,
            running_val_count_per_target,
        )
        
        if self.use_wandb:
            metrics_dict = {
                "epoch": epoch,
                "epoch_val_loss": avg_val_loss,
            }
            metrics_dict.update(target_metrics)
            wandb.log(metrics_dict, step=self.global_example_ct)
        
        return avg_val_loss
