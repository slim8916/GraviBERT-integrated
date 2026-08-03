#!/usr/bin/env python3
"""
Evaluate already fine-tuned GraviBERT models on bug-presence test subsets.

This script does not train. It:
  1. fits the target scaler on the evaluated model's own training split,
  2. loads an explicitly requested fine-tuning configuration and best.pth,
  3. evaluates on named test subsets such as T_ok and T_fail,
  4. writes one JSON summary containing the requested model and subsets.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Tuple

import h5py
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def parse_subset(value: str) -> Tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Subset must be formatted as NAME=/path/to/test.h5")
    name, path = value.split("=", 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError("Subset name cannot be empty")
    return name, Path(path)


def labels_from_h5(path: Path, signal_key: str = "noisy_signal_hp") -> np.ndarray:
    labels = []
    d_key = "final_distance_for_snr" if "noisy" in signal_key else "distance"
    with h5py.File(path, "r") as h5:
        for group_name in sorted(h5.keys()):
            group = h5[group_name]
            labels.append(
                [
                    float(group.attrs["mass1"]),
                    float(group.attrs["mass2"]),
                    float(group.attrs["chi_eff"]),
                    float(group.attrs[d_key]),
                ]
            )
    return np.asarray(labels, dtype=np.float32)


def fit_target_scaler(train_h5: Path, min_max: bool, normalize: bool):
    train_labels = labels_from_h5(train_h5)
    if min_max:
        scaler = MinMaxScaler()
    elif normalize:
        scaler = StandardScaler()
    else:
        return None
    scaler.fit(train_labels)
    return scaler


def build_test_loader(
    dataset_module,
    test_h5: Path,
    scaler,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    t_samples: int,
    seed: int,
) -> DataLoader:
    X_test, M_test, y_test = dataset_module.Datasetnoise(str(test_h5), t_samples)
    if scaler is not None:
        y_test = scaler.transform(y_test)

    dataset = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(M_test, dtype=torch.bool),
        torch.tensor(y_test, dtype=torch.float32),
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    runtime_kwargs = {}
    if num_workers > 0:
        runtime_kwargs = {
            "persistent_workers": True,
            "prefetch_factor": 2,
        }

    def seed_worker(worker_id):
        worker_seed = seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
        worker_init_fn=seed_worker,
        **runtime_kwargs,
    )


def load_config(config_module, config_path: Path):
    if not config_path.exists():
        raise FileNotFoundError(f"Required model config not found: {config_path}")
    config = config_module.Config.load_json(str(config_path))
    config.wandb.use_wandb = False
    config.wandb.hyperparameters["use_test_loader"] = True
    return config


def load_finetuned_checkpoint(model, checkpoint_path: Path) -> None:
    """Load a fine-tuned checkpoint saved by Trainer, DDP, or torch.compile."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    if not isinstance(checkpoint, dict):
        raise TypeError(
            f"Expected a state-dict checkpoint at {checkpoint_path}, "
            f"got {type(checkpoint).__name__}"
        )

    normalized = {}
    for key, value in checkpoint.items():
        clean_key = key
        changed = True
        while changed:
            changed = False
            for prefix in ("module.", "_orig_mod."):
                if clean_key.startswith(prefix):
                    clean_key = clean_key[len(prefix) :]
                    changed = True
        normalized[clean_key] = value
    model.load_state_dict(normalized)


def json_safe(value):
    """Convert NumPy/PyTorch scalar containers into JSON-serializable values."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, torch.Tensor):
        return json_safe(value.detach().cpu().tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameter-inference-dir", required=True, type=Path)
    parser.add_argument(
        "--train-h5",
        required=True,
        type=Path,
        help="Training split used by the evaluated model; used to refit its target scaler.",
    )
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Fine-tuning JSON configuration used to construct the evaluated model.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="Fine-tuned best.pth (or equivalent model state dict) to evaluate.",
    )
    parser.add_argument(
        "--model-id",
        required=True,
        help="Condition label recorded in the output summary, for example M1, M2, or M3.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--subset", action="append", required=True, type=parse_subset)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-mc-samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-mc-dropout", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    parameter_dir = args.parameter_inference_dir.resolve()
    if not parameter_dir.exists():
        raise FileNotFoundError(parameter_dir)
    config_path = args.config.resolve()
    checkpoint_path = args.checkpoint.resolve()
    train_h5 = args.train_h5.resolve()
    if not train_h5.is_file():
        raise FileNotFoundError(f"Training split not found: {train_h5}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Fine-tuned checkpoint not found: {checkpoint_path}")
    sys.path.insert(0, str(parameter_dir))

    from config import config as config_module
    from dataset import dataset as dataset_module
    from models.encoder_transformer import get_model_by_name
    from trainer.trainer import Trainer
    from utils.common import configure_torch_performance, set_seed

    args.output_dir.mkdir(parents=True, exist_ok=True)

    subsets = dict(args.subset)
    for subset_name, subset_path in subsets.items():
        if not subset_path.exists():
            raise FileNotFoundError(f"Subset {subset_name} not found: {subset_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = args.model_id.strip()
    if not model_id:
        raise ValueError("--model-id cannot be empty")
    print(f"Using device: {device}")
    print(f"Evaluating model: {model_id}")
    print(f"Subsets: {json.dumps({k: str(v) for k, v in subsets.items()}, indent=2)}")

    config = load_config(config_module, config_path)
    experiment_name = config.experiment_name
    scaler = fit_target_scaler(
        train_h5,
        min_max=bool(config.dataset.min_max and config.dataset.scale_targets),
        normalize=bool(config.dataset.normalize and config.dataset.scale_targets),
    )
    print(f"Configuration: {config_path}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Target scaler fitted on: {train_h5}")

    summary = {
        "inputs": {
            "parameter_inference_dir": str(parameter_dir),
            "train_h5": str(train_h5),
            "config": str(config_path),
            "checkpoint": str(checkpoint_path),
            "subsets": {name: str(path) for name, path in subsets.items()},
            "models": [model_id],
            "num_mc_samples": 0 if args.no_mc_dropout else args.num_mc_samples,
        },
        "results": {},
        "comparisons": {},
    }

    config.dataset.batch_size = args.batch_size
    config.dataset.num_workers = args.num_workers
    config.dataset.pin_memory = True
    config.dataset.seed = args.seed
    config.wandb.hyperparameters["batch_size"] = args.batch_size
    config.wandb.hyperparameters["seed"] = args.seed

    set_seed(args.seed)
    configure_torch_performance(config, device)

    model = get_model_by_name(config, device)
    if device.type == "cuda" and config.performance.sync_batchnorm:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    load_finetuned_checkpoint(model, checkpoint_path)

    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0)
    target_names = config.wandb.hyperparameters.get("target_names", ["mass1", "mass2", "ef", "d"])

    summary["results"][model_id] = {
        "experiment_name": experiment_name,
        "config": str(config_path),
        "checkpoint": str(checkpoint_path),
        "subsets": {},
    }

    for subset_name, subset_path in subsets.items():
        output_dir = args.output_dir / model_id / subset_name
        result_path = output_dir / "test_results.json"
        print("\n" + "=" * 60)
        print(f"Evaluating {model_id} on {subset_name}")
        print(f"checkpoint: {checkpoint_path}")
        print(f"test_h5: {subset_path}")
        print("=" * 60)

        test_loader = build_test_loader(
            dataset_module=dataset_module,
            test_h5=subset_path,
            scaler=scaler,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=True,
            t_samples=config.dataset.t_samples,
            seed=args.seed,
        )

        trainer = Trainer(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=None,
            scheduler_type=None,
            train_loader=None,
            val_loader=None,
            test_loader=test_loader,
            num_epochs=0,
            save_dir=str(checkpoint_path.parent),
            scaler_y=scaler,
            device=device,
            early_stopping_patience=None,
            accumulation_steps=1,
            target_names=target_names,
            use_wandb=False,
            log_interval=20,
            wandb_config=config.wandb.hyperparameters,
            distributed=False,
            rank=0,
            world_size=1,
            config=config,
        )

        # Trainer.test normally reloads save_dir/best.pth. Point save_dir at the
        # checkpoint file itself so the explicitly normalized state loaded above
        # remains authoritative, including for DDP/torch.compile checkpoints.
        trainer.save_dir = str(checkpoint_path)

        results = trainer.test(
            mc_dropout_enabled=not args.no_mc_dropout,
            num_mc_samples=args.num_mc_samples,
            test_loader=True,
            output_dir=str(output_dir),
        )

        summary["results"][model_id]["subsets"][subset_name] = {
            "test_h5": str(subset_path),
            "output_dir": str(output_dir),
            "result_json": str(result_path),
            "metrics": results,
        }

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    summary_path = args.output_dir / "summary.json"
    summary = json_safe(summary)
    summary_path.write_text(json.dumps(summary, indent=2))
    print("\nWrote summary:", summary_path)
    print(json.dumps(summary["comparisons"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
