from library import *
#----------------------------------------------------------#
import os
import torch
import numpy as np
import wandb
from typing import Optional, Dict, Any, List, Tuple, Callable
#----------------------------------------------------------#
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm
#----------------------------------------------------------#
from sklearn.metrics import r2_score, mean_absolute_error
import time
import pandas as pd
import json
from utils.common import autocast_context
from utils.distributed import barrier, reduce_sum_tensor, unwrap_model


class PreTrainer:
    """
    Handles the self-supervised pre-training loop. Includes training and validation loop and logging to wandb.
    """
    def __init__(self,
                 model: torch.nn.Module,
                 optimizer: torch.optim.Optimizer,
                 scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
                 train_loader: torch.utils.data.DataLoader,
                 val_loader: torch.utils.data.DataLoader,
                 save_dir: str,
                 num_epochs: int,
                 device: str,
                 use_wandb: bool = True,
                 distributed: bool = False,
                 rank: int = 0,
                 world_size: int = 1,
                 config=None):
        """
        Initializes the PreTrainer.

        Args:
            model: The GWPretrainer model wrapper.
            optimizer: The optimizer (e.g., AdamW).
            scheduler: The learning rate scheduler.
            train_loader: DataLoader for the training set.
            val_loader: DataLoader for the validation set.
            save_dir: Directory to save checkpoints and logs.
            num_epochs: The total number of epochs to train for.
            device: The device to run on ('cuda' or 'cpu').
            use_wandb (bool): If True, enables logging to Weights & Biases.
        """
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.save_dir = save_dir
        self.num_epochs = num_epochs
        self.device = device
        self.best_val_loss = float('inf')
        self.distributed = distributed
        self.rank = rank
        self.world_size = world_size
        self.is_main_process = rank == 0
        self.config = config
        self.performance = getattr(config, "performance", None)
        self.non_blocking_transfer = bool(getattr(self.performance, "non_blocking_transfer", False))
        self.zero_grad_set_to_none = bool(getattr(self.performance, "zero_grad_set_to_none", False))
        self.nonfinite_check_interval = int(getattr(self.performance, "nonfinite_check_interval", 0) or 0)
        self.progress_update_interval = int(getattr(self.performance, "progress_update_interval", 20) or 0)
        
        self.use_wandb = use_wandb and (wandb is not None)
        if self.use_wandb:
            # Watch the model to log gradients and parameters, criterion is in model.
            wandb.watch(self.model, log='all', log_freq=100)

        if self.is_main_process:
            os.makedirs(save_dir, exist_ok=True)
        barrier()
        print("PreTrainer initialized.")

    def _should_check_nonfinite(self, batch_idx: int) -> bool:
        return self.nonfinite_check_interval > 0 and (batch_idx + 1) % self.nonfinite_check_interval == 0

    def _should_update_progress(self, batch_idx: int, num_batches: int) -> bool:
        return (
            self.progress_update_interval > 0
            and ((batch_idx + 1) % self.progress_update_interval == 0 or (batch_idx + 1) == num_batches)
        )

    def _graph_connected_zero_loss(self):
        """
        Build a scalar zero loss connected to every trainable parameter.

        This is used only for defensive DDP synchronization when a non-finite
        loss is detected. It lets every rank complete a backward pass with zero
        gradients, then skip the optimizer update without leaving DDP reduction
        state inconsistent.
        """
        zero_loss = None
        for param in self.model.parameters():
            if param.requires_grad:
                param_zero = param.sum() * 0.0
                zero_loss = param_zero if zero_loss is None else zero_loss + param_zero

        if zero_loss is None:
            zero_loss = torch.zeros((), device=self.device, requires_grad=True)

        return zero_loss

    def pretrain(self):
        """
        Starts and manages the entire pre-training process.
        """

        log_file_path = os.path.join(self.save_dir, 'pretraining_log.csv')
        if self.is_main_process:
            log_df = pd.DataFrame(columns=['epoch', 'avg_train_loss', 'avg_val_loss', 'learning_rate', 'duration_sec']) # another layer of saving and logging
            log_df.to_csv(log_file_path, index=False)
        barrier()
        
        training_start_time = time.time()
        print("Starting Pre-training...")

        for epoch in range(self.num_epochs):
            epoch_start_time = time.time()

            train_sampler = getattr(self.train_loader, "sampler", None)
            if hasattr(train_sampler, "set_epoch"):
                train_sampler.set_epoch(epoch)
            
            avg_train_loss = self._train_one_epoch(epoch)
            avg_val_loss = self._validate_one_epoch(epoch)

            epoch_duration = time.time() - epoch_start_time
            current_lr = self.optimizer.param_groups[0]['lr']

            print(f"Epoch {epoch+1} Summary | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f} | LR: {current_lr:.2e}")

            epoch_results = {'epoch': epoch + 1, 'avg_train_loss': avg_train_loss, 'avg_val_loss': avg_val_loss,
                             'learning_rate': current_lr, 'duration_sec': epoch_duration}
            if self.is_main_process:
                pd.DataFrame([epoch_results]).to_csv(log_file_path, mode='a', header=False, index=False)

            if self.use_wandb:
                wandb.log({
                    "Epoch": epoch + 1,
                    "Train Loss (Epoch)": avg_train_loss,
                    "Validation Loss (Epoch)": avg_val_loss,
                    "Learning Rate": current_lr
                })

            if avg_val_loss < self.best_val_loss:
                self.best_val_loss = avg_val_loss
                self._save_best_weights()
            if (epoch + 1) % 10 == 0:
                self._save_periodic_checkpoint(epoch + 1)

        total_time = time.time() - training_start_time
        print(f"\nPre-training finished in {total_time / 3600:.2f} hours.")
        print(f"Best validation loss: {self.best_val_loss:.6f}")

    def _train_one_epoch(self, epoch_num: int) -> float:
        """
        Runs one epoch of training.
        """
        self.model.train()
        total_loss = torch.zeros((), dtype=torch.float64, device=self.device)
        total_count = 0
        iterator = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch_num+1} Training",
            disable=not self.is_main_process
        )

        for batch_idx, batch in enumerate(iterator):
            original, masked, padding, loss_mask = [
                b.to(self.device, non_blocking=self.non_blocking_transfer) for b in batch
            ]
            
            with autocast_context(self.config, self.device):
                loss = self.model(original, masked, padding, loss_mask)

            bad_loss = False
            if self._should_check_nonfinite(batch_idx):
                bad_loss_tensor = ~torch.isfinite(loss.detach())
                if self.distributed:
                    bad_loss_count = reduce_sum_tensor(bad_loss_tensor.to(dtype=torch.float64), self.device).item()
                    bad_loss = bad_loss_count > 0
                else:
                    bad_loss = bool(bad_loss_tensor.item())

            if bad_loss:
                print("Warning: NaN or Inf loss detected. Skipping update.")
                self.optimizer.zero_grad(set_to_none=self.zero_grad_set_to_none)
                if self.distributed:
                    self._graph_connected_zero_loss().backward()
                    self.optimizer.zero_grad(set_to_none=self.zero_grad_set_to_none)
                continue

            self.optimizer.zero_grad(set_to_none=self.zero_grad_set_to_none)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            if self.scheduler: # cosine sheduler
                self.scheduler.step()

            batch_size = original.size(0)
            total_loss += loss.detach().to(dtype=torch.float64) * batch_size
            total_count += batch_size
            if self._should_update_progress(batch_idx, len(self.train_loader)):
                iterator.set_postfix(loss=float(loss.detach().float().item()))

        if self.distributed:
            total_loss = reduce_sum_tensor(total_loss, self.device).item()
            total_count = reduce_sum_tensor(total_count, self.device).item()
        else:
            total_loss = total_loss.item()

        return total_loss / max(total_count, 1.0)

    def _validate_one_epoch(self, epoch_num: int) -> float:
        """
        Runs one epoch of validation.
        """
        self.model.eval()
        total_loss = torch.zeros((), dtype=torch.float64, device=self.device)
        total_count = 0
        iterator = tqdm(
            self.val_loader,
            desc=f"Epoch {epoch_num+1} Validation",
            disable=not self.is_main_process
        )

        with torch.no_grad():
            for batch_idx, batch in enumerate(iterator):
                original, masked, padding, loss_mask = [
                    b.to(self.device, non_blocking=self.non_blocking_transfer) for b in batch
                ]
                with autocast_context(self.config, self.device):
                    loss = self.model(original, masked, padding, loss_mask)
                bad_loss = False
                if self._should_check_nonfinite(batch_idx):
                    bad_loss = bool((~torch.isfinite(loss.detach())).item())
                if not bad_loss:
                    batch_size = original.size(0)
                    total_loss += loss.detach().to(dtype=torch.float64) * batch_size
                    total_count += batch_size
                if self._should_update_progress(batch_idx, len(self.val_loader)):
                    iterator.set_postfix(loss=float(loss.detach().float().item()))

        if self.distributed:
            total_loss = reduce_sum_tensor(total_loss, self.device).item()
            total_count = reduce_sum_tensor(total_count, self.device).item()
        else:
            total_loss = total_loss.item()

        return total_loss / max(total_count, 1.0)

    def _save_best_weights(self):
        """
        Saves the weights of the core components for downstream fine-tuning.
        """
        if not self.is_main_process:
            return
        core_model = unwrap_model(self.model)
        shared_weights = {
            "feature_extractor": core_model.feature_extractor.state_dict(),
            "projection": core_model.projection.state_dict(),
            "pos_encoder.pe": core_model.pos_encoder.pe,
            "transformer_encoder": core_model.transformer_encoder.state_dict()
        }
        save_path = os.path.join(self.save_dir, 'best_pretrained_weights.pth')
        torch.save(shared_weights, save_path)
        print(f"Saved new best weights to {save_path} (Val Loss: {self.best_val_loss:.6f})")

        if self.use_wandb:
            wandb.run.summary["best_validation_loss"] = self.best_val_loss
    def _save_periodic_checkpoint(self, epoch):
        """
        Saves model every 10 epochs
        """
        if not self.is_main_process:
            return
        save_path = os.path.join(self.save_dir, f"pretrained_weights_epoch_{epoch}.pth")
        torch.save(unwrap_model(self.model).state_dict(), save_path)
        print("Periodic checkpoint saved")
