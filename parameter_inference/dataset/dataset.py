
"""
Dataset handling script. Here, we define the dataset loaders and preprocessings.
"""

import os
import h5py
import numpy as np
import pandas as pd
import random
#----------------------------------------------------------#
import torch
from functools import partial
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from scipy import signal as scipy_signal
#----------------------------------------------------------#
from library import *


def _seed_worker(worker_id, seed, rank=0):
    worker_seed = seed + rank * 100000 + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _loader_runtime_kwargs(num_workers):
    if num_workers > 0:
        return {
            "persistent_workers": True,
            "prefetch_factor": 2,
        }
    return {}

def preprocess_waveforms_with_mask(data, max_length=4096):
    """
    Preprocesses waveforms: scales, truncates or pads, and returns masks.
    """
    max_length = (max_length // 64) * 64 # this might prevents some problems with convolutions
    processed_waveforms = []
    processed_masks = []
    for waveform in data:
        waveform_scaled = waveform * 1e21
        original_length = len(waveform_scaled)
        if original_length > max_length:
            final_waveform = waveform_scaled[-max_length:]
            mask = np.ones(max_length, dtype=bool)
        else:
            padding_length = max_length - original_length
            final_waveform = np.pad(waveform_scaled, (padding_length, 0), 'constant', constant_values=0)
            mask = np.concatenate([np.zeros(padding_length, dtype=bool), np.ones(original_length, dtype=bool)])
        processed_waveforms.append(final_waveform)
        processed_masks.append(mask)
    return processed_waveforms, processed_masks


def _load_data(file_path, max_length, signal_key):
    """
    Helper function to load data from an HDF5 file.
    """
    waveforms_raw = []
    y_labels = []
    t = []
    with h5py.File(file_path, 'r') as f:
        for entry in f.keys():
            data_i = f[entry]
            M1 = data_i.attrs['mass1']
            M2 = data_i.attrs['mass2']
            es = data_i.attrs['chi_eff']
            d_key = 'final_distance_for_snr' if 'noisy' in signal_key else 'distance'
            d = data_i.attrs[d_key]
            
            waveform_data = np.array(data_i[signal_key])
            times = np.array(data_i.get('times', [])) # Use .get for safety
            
            waveforms_raw.append(waveform_data)
            t.append(times)
            y_labels.append([M1, M2, es, d])

    y_labels = np.array(y_labels, dtype=np.float32)
    X_padded, M_masks = preprocess_waveforms_with_mask(waveforms_raw, max_length=max_length)
    X_padded = np.array(X_padded, dtype=np.float32)
    M_masks = np.array(M_masks, dtype=bool) # padding masks
    
    # the outputs are: Waves, masks, labels
    return X_padded, M_masks, y_labels

def IDataset(file_path, max_length):
    """Loads clean signal data from a specified HDF5 file."""
    return _load_data(file_path, max_length, signal_key='hp')

def Datasetnoise(file_path, max_length):
    """Loads noisy signal data from a specified HDF5 file."""
    return _load_data(file_path, max_length, signal_key='noisy_signal_hp')
    

def get_dataset(config, val_path=None, test_path=None, hyperparameter=False):
    """
    Gets and processes datasets.
    
    This function supports two modes:
    1. If val_path and test_path are provided, it loads them as dedicated validation
       and test sets. The main path in `config` is used for training.
    2. If val_path or test_path are None, it falls back to splitting the main
       dataset into train, validation, and test sets.
    """
    dataset_loader = globals()[config.name]
    max_length = config.t_samples
    
    print(f"Loading main/training data from: {config.simGWpath}")
    X_train, M_train, y_train = dataset_loader(config.simGWpath, max_length)

    if val_path and test_path:
        print(f"Loading dedicated validation set from: {val_path}")
        X_val, M_val, y_val = dataset_loader(val_path, max_length)
        
        print(f"Loading dedicated test set from: {test_path}")
        X_test, M_test, y_test = dataset_loader(test_path, max_length)
    else:
        print("Validation/Test path not provided. Splitting main dataset.")
        test_size = config.test_size if hasattr(config, 'test_size') else 0.1
        val_ratio_from_train_val = config.test_ratio if hasattr(config, 'test_ratio') else 0.1 / (1.0 - test_size)
        
        train_val, X_test, M_train_val, M_test, y_train_val, y_test = train_test_split(
            X_train, M_train, y_train, test_size=test_size, random_state=config.seed, shuffle=True
        )
        X_train, X_val, M_train, M_val, y_train, y_val = train_test_split(
            train_val, M_train_val, y_train_val, test_size=val_ratio_from_train_val, random_state=config.seed, shuffle=True
        )

    # --- Target Scaling Logic  (usually min max)---
    scaler_y = None
    if hasattr(config, 'scale_targets') and config.scale_targets:
        print('Initializing target scaler.')
        if config.min_max:
            print('Using MinMaxScaler for targets.')
            scaler_y = MinMaxScaler()
        elif config.normalize:
            print('Using StandardScaler for targets.')
            scaler_y = StandardScaler()
        
        if scaler_y:
            print('Fitting scaler on TRAINING targets and transforming all splits.')
            # Fit scaler ONLY on training data
            y_train = scaler_y.fit_transform(y_train)
            # Transform validation and test data with the fitted scaler
            y_val = scaler_y.transform(y_val)
            y_test = scaler_y.transform(y_test)
            
    if hyperparameter:
        return X_train, M_train, X_val, M_val, y_train, y_val, scaler_y
    else:
        return X_train, M_train, X_val, M_val, X_test, M_test, y_train, y_val, y_test, scaler_y


def get_loaders(config, train, train_masks, val, val_masks, y_train, y_val, hyperparameter,
                test=None, test_masks=None, y_test=None,
                distributed=False, rank=0, world_size=1):
    """
    Creates data loaders including padding masks.
    """
    batch_size = config.batch_size
    num_workers = config.num_workers if hasattr(config, 'num_workers') else 4
    pin_memory = config.pin_memory if hasattr(config, 'pin_memory') else False
    seed = config.seed
    rank_seed = seed + rank * 100000
    np.random.seed(rank_seed)
    random.seed(rank_seed)
    g = torch.Generator()
    g.manual_seed(rank_seed)


    # data, mask, labels
    train_dataset = TensorDataset(torch.tensor(train, dtype=torch.float32), torch.tensor(train_masks, dtype=torch.bool), torch.tensor(y_train, dtype=torch.float32))
    val_dataset = TensorDataset(torch.tensor(val, dtype=torch.float32), torch.tensor(val_masks, dtype=torch.bool), torch.tensor(y_val, dtype=torch.float32))

    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=config.shuffle,
        seed=seed,
        drop_last=False,
    ) if distributed else None
    val_sampler = DistributedSampler(
        val_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
        seed=seed,
        drop_last=False,
    ) if distributed else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(config.shuffle and train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=g,
        worker_init_fn=lambda worker_id: _seed_worker(worker_id, seed, rank),
        **_loader_runtime_kwargs(num_workers),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=g,
        worker_init_fn=lambda worker_id: _seed_worker(worker_id, seed, rank),
        **_loader_runtime_kwargs(num_workers),
    )

    if hyperparameter:
        return train_loader, val_loader
        
    test_dataset = TensorDataset(torch.tensor(test, dtype=torch.float32), torch.tensor(test_masks, dtype=torch.bool), torch.tensor(y_test, dtype=torch.float32))
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=g,
        worker_init_fn=lambda worker_id: _seed_worker(worker_id, seed, rank),
        **_loader_runtime_kwargs(num_workers),
    )
    
    return train_loader, val_loader, test_loader


    #------------------------------------------------------------------------------------------------------
    # Pretraining logic

def create_geometric_segment_mask_batch( waveforms_batch, padding_masks_batch, masking_ratio, mask_segment_mean_len):
    """
    Creates a batch of dynamically masked waveforms and their corresponding loss masks.
    This is the approximation to the markov chain
    """
    B, L = waveforms_batch.shape
    device = waveforms_batch.device

    # Calculate probabilities for geometric distribution
    if 0 < masking_ratio < 1:
        mean_unmasked_len = ((1.0 - masking_ratio) / masking_ratio) * mask_segment_mean_len
    else:
        mean_unmasked_len = float('inf') if masking_ratio == 0 else 0
    
    p_mask = 1.0 / mask_segment_mean_len if mask_segment_mean_len > 0 else 1.0
    p_unmask = 1.0 / mean_unmasked_len if mean_unmasked_len > 0 and mean_unmasked_len != float('inf') else 0.0

    keep_mask_batch = torch.zeros(B, L, dtype=torch.bool, device=device)
    loss_mask_batch = torch.zeros(B, L, dtype=torch.bool, device=device)

    for i in range(B):
        current_pos = 0
        is_unmasked_segment = random.random() > masking_ratio
        while current_pos < L:
            p = p_unmask if is_unmasked_segment else p_mask
            segment_len = int(np.random.geometric(p)) if p > 0 else L - current_pos
            segment_len = max(1, segment_len)
            end_pos = min(current_pos + segment_len, L)

            if is_unmasked_segment:
                keep_mask_batch[i, current_pos:end_pos] = True
            else:
                # Only apply loss to parts that are not padding
                valid_in_segment = padding_masks_batch[i, current_pos:end_pos]
                loss_mask_batch[i, current_pos:end_pos][valid_in_segment] = True

            current_pos = end_pos
            is_unmasked_segment = not is_unmasked_segment

    masked_waveforms_batch = waveforms_batch * keep_mask_batch.float()
    return masked_waveforms_batch, loss_mask_batch


def collate_fn_masking(batch, masking_ratio, mask_segment_mean_len):
    """
    The collate function that applies dynamic masking to a batch.
    """
    waveforms = torch.stack([item[0] for item in batch])
    padding_masks = torch.stack([item[1] for item in batch])
    masked_waveforms, loss_masks = create_geometric_segment_mask_batch(
        waveforms, padding_masks, masking_ratio, mask_segment_mean_len
    )
    return waveforms, masked_waveforms, padding_masks, loss_masks


def get_pretraining_dataloaders(
    train_file_path,
    val_file_path,
    batch_size,
    masking_ratio,
    mask_segment_mean_len,
    max_length=4096,
    num_workers=0,
    pin_memory=True,
    seed=42,
    distributed=False,
    rank=0,
    world_size=1,
):
    """
    Creates and returns the training and validation DataLoaders for the pre-training task.

    This function handles loading data, creating PyTorch Datasets,
    and configuring DataLoaders with the custom dynamic masking collate function.

    Args:
        train_file_path (str): Path to the HDF5 file for training.
        val_file_path (str): Path to the HDF5 file for validation.
        batch_size (int): The number of samples per batch.
        masking_ratio (float): The proportion of each waveform to be masked.
        mask_segment_mean_len (int): The average length of a masked segment.
        max_length (int): The sequence length to pad or truncate waveforms to.
        num_workers (int): The number of subprocesses to use for data loading.
        seed (int): Random seed for the DataLoader's shuffle generator.

    Returns:
        Tuple[DataLoader, DataLoader]: A tuple containing the training and validation DataLoaders.
    """

    X_train, M_train, _ = _load_data(train_file_path, max_length, 'noisy_signal_hp')
    X_val, M_val, _ = _load_data(val_file_path, max_length, 'noisy_signal_hp')
    print(f"Data loaded: {len(X_train)} training samples, {len(X_val)} validation samples.")

    train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(M_train))
    val_dataset = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(M_val))

    collate_with_masking = partial(
        collate_fn_masking,
        masking_ratio=masking_ratio,
        mask_segment_mean_len=mask_segment_mean_len
    )
    
    g = torch.Generator()
    rank_seed = seed + rank * 100000
    np.random.seed(rank_seed)
    random.seed(rank_seed)
    g.manual_seed(rank_seed)
    
    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=seed,
        drop_last=False,
    ) if distributed else None
    val_sampler = DistributedSampler(
        val_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
        seed=seed,
        drop_last=False,
    ) if distributed else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=g,
        worker_init_fn=lambda worker_id: _seed_worker(worker_id, seed, rank),
        collate_fn=collate_with_masking,
        **_loader_runtime_kwargs(num_workers),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=lambda worker_id: _seed_worker(worker_id, seed, rank),
        collate_fn=collate_with_masking,
        **_loader_runtime_kwargs(num_workers),
    )
    
    print(
        "Pre-training DataLoaders created successfully. "
        f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}."
    )
    return train_loader, val_loader
