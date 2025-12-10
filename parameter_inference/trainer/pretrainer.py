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
                 use_wandb: bool = True):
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
        
        self.use_wandb = use_wandb and (wandb is not None)
        if self.use_wandb:
            # Watch the model to log gradients and parameters, criterion is in model.
            wandb.watch(self.model, log='all', log_freq=100)

        os.makedirs(save_dir, exist_ok=True)
        print("PreTrainer initialized.")

    def pretrain(self):
        """
        Starts and manages the entire pre-training process.
        """

        log_file_path = os.path.join(self.save_dir, 'pretraining_log.csv')
        log_df = pd.DataFrame(columns=['epoch', 'avg_train_loss', 'avg_val_loss', 'learning_rate', 'duration_sec']) # another layer of saving and logging
        log_df.to_csv(log_file_path, index=False)
        
        training_start_time = time.time()
        print("Starting Pre-training...")

        for epoch in range(self.num_epochs):
            epoch_start_time = time.time()
            
            avg_train_loss = self._train_one_epoch(epoch)
            avg_val_loss = self._validate_one_epoch(epoch)

            epoch_duration = time.time() - epoch_start_time
            current_lr = self.optimizer.param_groups[0]['lr']

            print(f"Epoch {epoch+1} Summary | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f} | LR: {current_lr:.2e}")

            epoch_results = {'epoch': epoch + 1, 'avg_train_loss': avg_train_loss, 'avg_val_loss': avg_val_loss,
                             'learning_rate': current_lr, 'duration_sec': epoch_duration}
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
        total_loss = 0
        iterator = tqdm(self.train_loader, desc=f"Epoch {epoch_num+1} Training")

        for batch in iterator:
            original, masked, padding, loss_mask = [b.to(self.device) for b in batch]
            
            loss = self.model(original, masked, padding, loss_mask)

            if torch.isnan(loss) or torch.isinf(loss):
                print("Warning: NaN or Inf loss detected. Skipping update.")
                continue

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            if self.scheduler: # cosine sheduler
                self.scheduler.step()

            total_loss += loss.item()
            iterator.set_postfix(loss=loss.item())

        return total_loss / len(self.train_loader) if len(self.train_loader) > 0 else 0

    def _validate_one_epoch(self, epoch_num: int) -> float:
        """
        Runs one epoch of validation.
        """
        self.model.eval()
        total_loss = 0
        iterator = tqdm(self.val_loader, desc=f"Epoch {epoch_num+1} Validation")

        with torch.no_grad():
            for batch in iterator:
                original, masked, padding, loss_mask = [b.to(self.device) for b in batch]
                loss = self.model(original, masked, padding, loss_mask)
                if not (torch.isnan(loss) or torch.isinf(loss)):
                    total_loss += loss.item()
                iterator.set_postfix(loss=loss.item())

        return total_loss / len(self.val_loader) if len(self.val_loader) > 0 else 0

    def _save_best_weights(self):
        """
        Saves the weights of the core components for downstream fine-tuning.
        """
        shared_weights = {
            "feature_extractor": self.model.feature_extractor.state_dict(),
            "projection": self.model.projection.state_dict(),
            "pos_encoder.pe": self.model.pos_encoder.pe,
            "transformer_encoder": self.model.transformer_encoder.state_dict()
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
        save_path = os.path.join(self.save_dir, f"pretrained_weights_epoch_{epoch}.pth")
        torch.save(self.model.state_dict(), save_path)
        print("Periodic checkpoint saved")
