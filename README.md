# Gravitational Wave Inference with Transformers

This repository contains the code of $\texttt{GraviBERT}$, based on the paper **GraviBERT: Transformer-based inference for gravitational-wave time series** by Martin Benedikt and Ippocratis Saltas. It includes the model architecture, pretraining and fine-tuning scripts, model weights, and supporting notebooks.
**Paper**: https://arxiv.org/pdf/2512.21390.

***

## What is $\texttt{GraviBERT}$?

$\texttt{GraviBERT}$ is a deep learning model that brings together a transformer-based architecture, a multi-scale feature extractor, and a targeted pretraining strategy to learn stable representations of GW time-series data. Its design aims to capture waveform structure in a way that remains coherent under domain shifts, supporting point-estimate parameter inference in its current form. In its current form, the model accounts only for the model uncertainty through MC dropoputs. On going work revolves around extending it to full Bayesian inference task. Its pretraining strategy works as a proof-of-concept for the benefits of pretraining for gravitational wave inference. 

**Key results of pretrained model vs training from scratch**:

-- Up to 31% MAE reduction for in-domain parameter inference (point estimates).
-- Up to ~6.6× faster training convergence.
-- Domain adaptation: up to 47% error reduction and 15× faster convergence on small target datasets.
-- Cross-waveform transfer: up to 44% MAE reductions, R² > 0.9 for mass parameters at SNR = 10.

***

## 📊 Architecture Visualization

Below is a simplified overview of the GraviBERT architecture. We refer to the publication for more details.

```
Raw GW Waveform in the time domain
      │
      ▼
InceptionTime Feature Extractor
      │
      ▼
Transformer Encoder 
      │
      ▼
Regression Head
      │
      ▼
Physical Parameter Inference (e.g. black hole masses, spins)
```

- **Pretraining:** Unlabeled waveforms are masked in feature space and reconstructed by the model.
  
- **Fine-tuning:** The pretrained encoder is then adapted for supervised regression on labeled GW events.

***

## 📂 Directory Structure

The project is organized as follows to separate concerns like data handling, model definitions, and training logic.

```
.
├── configurations/         # Configuration files for different experiment types
│   ├── default_config.json # Complete default configuration for training
│   ├── pretrain_config.json # Optimized configuration for pretraining
├── data_configs # Configuration files for dataset generation
│   ├── et_default.json # ET dataset configuration
│   ├── ligo_default.json # Ligo dataset configuration
├── data/                   # Gravitational wave datasets (user-provided)
├── experiments/            # Unified output directory for all experiment results
│   ├── {experiment_name}/  # Training experiment results
│   │   ├── training_config.json
│   │   ├── timestamp.txt
│   │   ├── best_model.pth
│   │   ├── training_logs.csv
│   │   └── test_results/   # Test outputs and predictions
│   │       ├── predictions.csv
│   │       ├── mc_dropout_samples.npy
│   │       └── evaluation_metrics.json
│   └── {experiment_name}_pretrain_{timestamp}/ # Pretraining results
│       ├── pretrain_config.json
│       ├── timestamp.txt
│       ├── best_pretrained_weights.pth
│       └── pretraining_log.csv
├── config/
│   └── config.py           # Configuration dataclasses and utilities
├── dataset/
│   └── dataset.py          # Data loading and preprocessing logic
├── utils/                  # Shared utility functions
│   └── common.py           # Common functions (seed, scheduler, experiment info)
├── loss_functions/
│   └── loss_fun.py         # Custom loss function implementations
├── models/
│   └── encoder_transformer.py # Model architecture definitions (GraviBERT, etc.)
├── trainer/
│   ├── trainer.py          # Main training loop for supervised learning
│   └── pretrainer.py       # Pretraining loop for self-supervised learning
├── main.py                 # Main script for supervised training experiments
├── pretrain.py             # Script for self-supervised pretraining
├── generate_dataset.py     # Main script for GW dataset generation with configuration
├── data_generation_config.py # Configuration classes for dataset generation
├── noise_data_gen.py       # Legacy script to generate GW datasets
├── noise_data_gen_v2.py    # Core waveform generation functions
├── split_dataset.py        # Script to split datasets into train/val/test
├── get_subset_data.py      # Script to create smaller dataset subsets
├── library.py              # Import definitions
├── hyperparameter_search.py # Hyperparameter optimization script
├── requirements.txt
└── README.md
```

***

## 📁 Overview of File Formats

The code uses the following file formats for different purposes.

- **Waveforms:**  
  NumPy (`.npy`) files storing arrays of shape `[num_samples, sequence_length]`.  
  Each dataset entry represents a single GW time series.

- **Config files:**  
  JSON (`.json`) specifying dataset paths, batch sizes, hyperparameters, etc.

- **Model checkpoints:**  
  PyTorch (`.pth`) files containing saved model weights.

- **Metadata & Logging:**  
  CSV (`.csv`) files tabulating physical parameters associated to waveforms, or training/evaluation metadata.

***

## 🛠️ Installation

1.  **Create a Python virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

2.  **Install the required dependencies:**
    Install it using pip:
    ```bash
    pip install -r requirements.txt
    ```

3. **Hardware:**

    An NVIDIA GPU with ≥ 40GB VRAM is recommended for training. Training on CPU is possible, but it is much slower. Typical batch size should be about 250 – 256, depending on GPU memory.

***


## 📈 Running Experiments

The main script `main.py` is the entry point for all experiments. You can run it in several ways.

### 1. Supervised Training

**With specific configuration:**
```bash
python main.py --config configurations/default_config.json
```

**With default configuration:**
```bash
python main.py
```

### 2. Self-Supervised Pretraining

**With pretraining configuration:**
```bash
python pretrain.py --config configurations/pretrain_config.json
```

**With default pretraining settings:**
```bash
python pretrain.py
```

### 4. Fine-tune from a pre-trained model

To fine-tune, set `pretrained: true` in your JSON config and provide the path to the weights file in `pretrained_model_path`.

```json
{
    "dataset": {
        "pretrained": true,
        "pretrained_model_path": "path/to/your/best_pretrained_weights.pth"
    },
}
```

***

## ⚙️ Configuration

Experiments are controlled by JSON files. To create a new experiment, you can copy an existing `.json` file and modify the parameters.

The configuration is split into three main sections:
* `dataset`: Defines data paths, batch size, and preprocessing options.
* `wandb`: Contains hyperparameters for the model and training loop, logged to Weights & Biases.
* `pretrain`: Contains pretraining-specific settings (epochs, learning rate, masking parameters).

**Example Training Configuration (`my_experiment.json`):**
```json
{
  "dataset": {
    "name": "Datasetnoise",
    "simGWpath": "SNR10_subsets/train_20000.h5",
    "val_path": "SNR10_splits/val.h5",
    "test_path": "SNR10_splits/test.h5",
    "batch_size": 250,
    "seed": 42
  },
  "wandb": {
    "project": "test",
    "use_wandb": true,
    "hyperparameters": {
      "architecture": "GraviBERT",
      "lr": 0.0005,
      "epochs": 120,
      "scheduler": "CosineWithWarmup",
      "use_test_loader": true,
      "d_model": 256,
      "n_heads": 4,
      "num_layers": 4
    }
  },
  "pretrain": {
    "project": "GraviBERT-Pretraining",
    "epochs": 200,
    "batch_size": 256,
    "lr": 0.0001,
    "masking_ratio": 0.15,
    "mask_segment_len": 32
  },
  "experiment_name": "SNR10_NewTest"
}
```

### Results Storage

All experiment results are stored in a **unified directory structure**:

**Training Experiments:** `experiments/{experiment_name}/`
- `training_config.json` - Complete configuration used
- `timestamp.txt` - Experiment metadata
- `best_model.pth`, `latest_model.pth` - Model checkpoints
- `training_log.csv` - Training history and metrics
- `test_results/` - Test outputs, predictions, and MC dropout samples

**Pretraining Experiments:** `experiments/{experiment_name}_pretrain_{timestamp}/`
- `pretrain_config.json` - Configuration used
- `timestamp.txt` - Experiment metadata
- `best_pretrained_weights.pth` - Best pretraining weights for fine-tuning
- `pretraining_log.csv` - Pretraining history
- `pretrained_weights_epoch_X.pth` - Periodic checkpoints (saved every 10 epochs)

Note: The actual output directory is dynamically created as `experiments/{experiment_name}_pretrain_{YYYYMMDD_HHMMSS}/` regardless of the `pretrain_output_dir` setting in the config.

We use [Weights & Biases](https://wandb.ai/) to monitor experiments, but the system works without WandB as well.

***

## Running experiments without Weights & Biases

- If you do not have Weights & Biases (`wandb`) installed, you can either:
  - Install it with `pip install wandb`.
  - Or alternatively, set `"use_wandb": false` in the config file. Core training and evaluation will still work as usual.

***

## Data generation

### Quick Start
To generate a dataset with default parameters, simply run:

```bash
python generate_dataset.py
```

### Configurable Generation
For more control, you can use the configuration system:

**Using predefined configurations:**
```bash
# Generate ET dataset
python generate_dataset.py --config configurations/et_default.json

# Generate LIGO dataset
python generate_dataset.py --config configurations/ligo_default.json

```

**Custom configuration files:**
Create your own JSON configuration in `data_configs/` and modify parameters:
```json
{
  "m1_min": 5.0,
  "m1_max": 150.0,
  "m1_samples": 30,
  "target_snr": 30.0,
  "detector_type": "ET",
  "approximant": "IMRPhenomD",
  "output_dir": "my_custom_dataset",
  "experiment_name": "custom_experiment"
}
```

### Dataset Splitting
After generation, split your dataset into train/val/test sets:

```bash
python split_dataset.py --input_file /path/to/your/dataset.h5 --output_dir /path/to/save/splits/
```

This creates: 80% training, 10% validation, 10% test data. Update your config file paths:
```json
{
    "dataset": {
        "simGWpath": "path/to/train.h5",
        "val_path": "path/to/val.h5",
        "test_path": "path/to/test.h5"
    }
}
```

The preprocessing for deep learning will be done automatically in the experiment pipeline.

