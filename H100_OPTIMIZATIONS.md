# GraviBERT H100/DDP optimization notes

This fork adds optional H100/DDP performance settings while keeping the training
objective, model architecture, losses, dataset split logic, and
pretraining/fine-tuning flow the same.

Main performance changes:

- BF16 autocast is enabled by default through `config.performance.amp=true`.
- TF32/H100 matmul settings are enabled by default.
- cuDNN benchmark is enabled by default.
- DataLoader defaults use `num_workers=4` and `pin_memory=true`.
- Data transfers use `non_blocking=True` when configured.
- AdamW uses `fused=True` on CUDA when supported, with automatic fallback.
- Optimizer zeroing uses `set_to_none=True`.
- DDP can use `gradient_as_bucket_view=True`.
- Expensive NaN checks inside model forward are disabled by default.
- Expensive pretraining non-finite-loss all-reduce checks are configurable and
  disabled by default (`nonfinite_check_interval=0`).
- Pretraining loss/progress display synchronizes only every
  `progress_update_interval` batches by default.
- Pretraining now passes the performance config into `PreTrainer`, so BF16
  autocast/non-blocking transfers/zero-grad settings apply inside the loop.
- Supervised train/validation MAE and R² bookkeeping is accumulated on GPU
  instead of copying predictions to CPU every batch.
- Supervised DDP validation is sharded across ranks and reduced back to global
  metrics instead of every rank evaluating the full validation set.
- Per-step supervised gradient debug scanning is disabled by default.
- SyncBatchNorm remains enabled by default for conservative behavior, but can
  be disabled with `sync_batchnorm=false` for a speed/quality comparison.
- `torch.compile` and DDP `static_graph` are available as opt-in toggles.
- Mask downsampling in `GraviBERT.forward()` reuses a registered module instead
  of constructing `MaxPool1d` layers on every forward pass.

Numerics:

- BF16 and non-deterministic cuDNN kernels can produce small numerical
  differences from the original FP32 code. Results should be scientifically
  similar, not bit-identical.
- For closer comparison with the original code, set:

```json
"performance": {
  "amp": false,
  "allow_tf32": false,
  "cudnn_benchmark": false,
  "deterministic": true,
  "fused_adamw": false,
  "zero_grad_set_to_none": false,
  "non_blocking_transfer": false,
  "ddp_gradient_as_bucket_view": false,
  "ddp_static_graph": false,
  "compile_model": false,
  "sync_batchnorm": true,
  "nonfinite_check_interval": 1,
  "progress_update_interval": 1,
  "gradient_debug": false
}
```

Debugging:

- To re-enable model forward NaN checks:

```bash
export GRAVIBERT_DEBUG_NAN=1
```

- To re-enable supervised per-step gradient scanning, set:

```json
"gradient_debug": true
```

Launch:

```bash
cd /path/to/GraviBERT-integrated/parameter_inference
torchrun \
  --nnodes="${NNODES}" \
  --nproc_per_node=4 \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  pretrain.py \
  --config configurations/your_pretrain_config.json
```
