# DDP training notes

This fork adds optional PyTorch `DistributedDataParallel` support for:

- supervised training / fine-tuning: `parameter_inference/main.py`
- self-supervised pretraining: `parameter_inference/pretrain.py`

The original non-DDP path still works with the normal command:

```bash
python main.py --config configurations/your_config.json --output_dir experiments
```

DDP is activated only when launched with multiple processes, for example via `torchrun`.

## Important batch-size rule

The config value:

```json
"batch_size": 250
```

is now the **per-GPU batch size** when using DDP.

So:

```text
global batch size = batch_size * number_of_gpus
```

If you want to keep the old effective batch size of about `250` on 4 GPUs, use:

```json
"batch_size": 62
```

because:

```text
62 * 4 = 248
```

If you keep `batch_size = 250` on 4 GPUs, then the effective batch size becomes:

```text
250 * 4 = 1000
```

That is a different training setup.

## Single-node 4-GPU supervised training

From:

```bash
cd /path/to/GraviBERT-integrated/parameter_inference
```

run:

```bash
torchrun \
  --standalone \
  --nnodes=1 \
  --nproc_per_node=4 \
  main.py \
  --config configurations/your_config.json \
  --output_dir experiments_ddp
```

Only rank 0 writes:

- checkpoints
- logs
- test results
- plots
- scaler file

## Single-node 4-GPU pretraining

```bash
cd /path/to/GraviBERT-integrated/parameter_inference

torchrun \
  --standalone \
  --nnodes=1 \
  --nproc_per_node=4 \
  pretrain.py \
  --config configurations/your_pretrain_config.json
```

## Multi-node launch pattern

Use this shape if the cluster allows multi-node GPU jobs:

```bash
torchrun \
  --nnodes="${NNODES}" \
  --nproc_per_node=4 \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  main.py \
  --config configurations/your_config.json \
  --output_dir experiments_ddp
```

`MASTER_ADDR` should usually be the hostname of the first allocated node.

## Minimal validation plan

Do not validate DDP on the full 104k dataset first. Use small subsets.

### Test 1: non-DDP vs torchrun with 1 process

Goal:

```text
prove the DDP-capable code still behaves like normal single-GPU code
```

Run one small config with:

```bash
python main.py --config configurations/small_test.json --output_dir experiments_single
```

Then run:

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=1 \
  main.py --config configurations/small_test.json --output_dir experiments_torchrun1
```

Expected:

```text
same dataset sizes
same model architecture
very similar or exact first-epoch losses
```

### Test 2: 4-GPU tiny overfit test

Use a tiny subset, for example 512–1024 samples, and train for 10–30 epochs.

Expected:

```text
training loss goes down clearly
validation/test path runs
rank 0 writes exactly one checkpoint set
```

### Test 3: 4-GPU small metric sanity test

Use 5k–10k samples for 5–10 epochs.

Expected:

```text
loss curve similar to single GPU
R²/MAE are in the same range
no hangs at epoch boundaries
```

## What changed in code

Main additions:

- `utils/distributed.py`
- DDP initialization in `main.py` and `pretrain.py`
- `DistributedSampler` in `dataset/dataset.py`
- rank-0-only logging/checkpointing in trainers
- DDP model wrapping
- SyncBatchNorm conversion for CUDA DDP

Single-process execution remains compatible with the original non-DDP workflow.
