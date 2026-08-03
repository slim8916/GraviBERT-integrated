# GraviBERT integrated fork: PyCBC noise bug, parallel generation, DDP training

This repository is a fork of the original
[GraviBERT](https://github.com/GraviBERT/GraviBERT) codebase for
transformer-based gravitational-wave parameter inference.

The model idea is kept unchanged: self-supervised denoising pretraining is
followed by supervised fine-tuning for source-parameter regression. This fork
adds engineering support around the original code:

- fixed PSD noise generation by default;
- an explicit `--buggy-noise` compatibility mode for reproducing the original
  data-generation behavior;
- deterministic parallel dataset generation;
- DistributedDataParallel (DDP) pretraining;
- DDP supervised training/fine-tuning;
- optional H100-oriented performance settings;
- ten-seed LIGO and ET studies of the noise-generation bug;
- the reproducer and regression fix contributed upstream to PyCBC.

The regression targets are:

```text
[mass1, mass2, ef, d]
```

where `ef` is the effective spin (`chi_eff`) and `d` is the final luminosity
distance after rescaling the waveform to the requested target SNR.

## 1. PyCBC noise-length bug

The relevant issue is inside PyCBC's `pycbc.noise.gaussian.noise_from_psd`.
The function receives a requested time-domain `length`, but internally
reconstructs its own segment length from the time step and the PSD frequency
spacing:

```python
N = int(1.0 / delta_t / psd.delta_f)
```

In affected PyCBC releases, including the `PyCBC==2.9.0` environment pinned by
this repository, the implementation reconstructs the internal segment length
with this expression. The pre-fix source can be inspected at the commit against
which the upstream correction was opened:

<https://github.com/gwastro/pycbc/blob/18cc40380af85ae9f7ded8b67f18be8b29ccc0b2/pycbc/noise/gaussian.py#L107>

Mathematically, for a consistent time/frequency grid:

```text
N = 1 / (delta_t * delta_f)
```

should be an integer equal to the requested time-series length. The problem is
that the calculation is done in floating point and then truncated with `int`.
For some valid grids, the floating-point result is slightly below the correct
integer:

```text
1016.999999999999886313
```

Then:

```python
int(1016.999999999999886313) == 1016
```

even though the correct length is `1017`. This makes PyCBC/LAL build an
internal segment with one fewer sample than expected. In GraviBERT data
generation this can trigger errors such as:

```text
XLAL Error - XLALSimNoise (LALSimNoise.c:162): Invalid argument
```

### How the original GraviBERT code handles this failure

The original repository does not fix the length reconstruction itself. It calls
PyCBC's `noise_from_psd(...)` directly.

For the LIGO generator, the exception propagates out of the single-waveform
generation function. The outer dataset-generation loop catches it, prints an
`Unexpected Error`, increments the seed/progress counter, and does not save that
waveform. In practice, this silently reduces the final dataset size and removes
specific parameter tuples from the generated dataset.

For the ET generator, the original code handles PSD-noise failure differently:
the `noise_from_psd(...)` call is inside a local `try/except`, and on exception
it falls back to simple Gaussian noise:

```python
noise_data = np.random.normal(0, 0.02 * np.mean(abs(hp)), len(hp))
noise = TimeSeries(noise_data, delta_t=delta_t, epoch=hp.start_time)
```

So the same underlying PyCBC length issue has different consequences:

| Detector path | Original behavior after PSD-noise failure |
|---|---|
| LIGO | sample is skipped/not saved |
| ET | sample is saved with fallback Gaussian noise |

This difference matters for reproducibility. In this fork, fixed mode avoids
the PyCBC length failure for both paths. The `--buggy-noise` mode reproduces the
original control flow intentionally, including LIGO skips and ET Gaussian
fallback. The ET fallback is seeded from the per-waveform seed in this fork so
that sequential and parallel compatibility runs are reproducible; the original
GraviBERT fallback used NumPy's process-global RNG.

### Minimal reproduction

This repository includes a small numerical reproducer:

```bash
python reproduce_pycbc_length_bug.py
```

Example output:

```text
========================================================================
requested_length = 1017
sampling_rate    = 4096 Hz
delta_t          = 0.000244140625
psd_delta_f      = 4.0275319567354968
raw              = 1016.999999999999886313
int(raw)         = 1016
round(raw)       = 1017
int matches?     = False
round matches?   = True
BUG TRIGGERED: int(raw) gives requested_length - 1
========================================================================
requested_length = 1024
sampling_rate    = 4096 Hz
delta_t          = 0.000244140625
psd_delta_f      = 4
raw              = 1024.000000000000000000
int(raw)         = 1024
round(raw)       = 1024
int matches?     = True
round matches?   = True
No bug triggered for this case
```

The reproducer does not require PyCBC; it isolates the floating-point
truncation mechanism.

The `1017`-sample example is sufficient to expose the arithmetic problem, but
odd-length FFT data raised a separate question during upstream review. An
independent even-length case isolates truncation from that discussion:

```text
requested_length = 186
sampling_rate    = 4096 Hz
raw              = 185.999999999999971578
int(raw)         = 185
round(raw)       = 186
```

The affected PyCBC implementation fails for this mathematically consistent
even-length grid, while nearest-integer rounding succeeds. This became the
regression case used for the upstream fix.

### Upstream PyCBC issue and merged fix

The failure had originally been reported in
[gwastro/pycbc#4864](https://github.com/gwastro/pycbc/issues/4864) in 2024.
In July 2026, the minimal grid reproducer above established that the exception
was caused by floating-point truncation rather than an imported PSD or a local
variable-name conflict. The issue was reopened to track the correction.

The fix was submitted from this work as
[gwastro/pycbc#5386](https://github.com/gwastro/pycbc/pull/5386), **“Fix
floating-point truncation in Gaussian noise grid lengths.”** It:

- changes the derived `N` calculation in `noise_from_psd` from truncation to
  nearest-integer rounding;
- applies the corresponding correction to the derived `flen` calculation in
  `noise_from_string`;
- leaves `int(length)` unchanged because `length` is a direct API argument;
- adds even-length regression tests for both code paths.

The pull request was merged into PyCBC `master` on July 30, 2026 as
[commit `08ccfb4`](https://github.com/gwastro/pycbc/commit/08ccfb4f8a43b9107badc87fdc27faf16f9e817b),
which closed issue #4864. A merge into `master` does not imply that every
installed PyCBC release contains the fix; check the installed version or source
before removing a downstream workaround.

### Local mitigation in this fork

This fork fixes the issue locally in:

```text
parameter_inference/noise_data_gen_v2.py
```

In the original path, both detector generators eventually call PyCBC directly:

```python
noise = noise_from_psd(length, delta_t, psd, seed=random_seed)
```

In fixed/default mode, this fork replaces that call with:

```python
noise = noise_from_psd_exact_length(length, delta_t, psd, seed=random_seed)
```

The patch is intentionally conservative. Inside
`noise_from_psd_exact_length(...)`, the code first reproduces PyCBC's internal
length reconstruction:

```python
reconstructed_length = int(1.0 / delta_t / psd.delta_f)
```

If this value is equal to the requested waveform/noise length, the code delegates
back to PyCBC unchanged:

```python
if reconstructed_length == length:
    return noise_from_psd(length, delta_t, psd, seed=seed)
```

Only when the reconstructed length differs from the requested length does the
fork avoid the PyCBC wrapper. In that case, it runs the same underlying LAL noise
simulation logic using the requested `length` explicitly:

```python
noise_ts = TimeSeries(zeros(length), delta_t=delta_t)
n = length // 2 + 1
stride = length // 2
psd_lal = (psd[0:n]).lal()
segment = TimeSeries(zeros(length), delta_t=delta_t).lal()
lalsimulation.SimNoise(segment, 0, psd_lal, randomness)
```

The output array is then filled in strides until exactly `length` samples are
written. This preserves the same PSD-coloured Gaussian-noise construction but
removes the unsafe floating-point-to-`int` length truncation from the control
path.

The call site is controlled by `use_buggy_noise`:

```python
if use_buggy_noise:
    noise = noise_from_psd(length, delta_t, psd, seed=random_seed)
else:
    noise = noise_from_psd_exact_length(length, delta_t, psd, seed=random_seed)
```

The original buggy behavior is still available for reproducibility:

```bash
cd parameter_inference
python generate_dataset.py \
  --config data_configs/ligo_default.json \
  --buggy-noise
```

or in a config file:

```json
{
  "use_buggy_noise": true
}
```

The default behavior is fixed/noisefix mode. Use `--buggy-noise` only when
intentionally reproducing the original data-generation behavior.

This repository keeps its local mitigation because its documented environment
pins `PyCBC==2.9.0`, which predates upstream PR #5386. The explicit
`--buggy-noise` path is also still needed to reproduce the historical LIGO and
ET conditions studied in Section 4. If the minimum supported PyCBC version is
later moved to a release containing PR #5386, the default local workaround can
be reevaluated separately from that compatibility mode.

## 2. Parallel dataset generation

The original data generator is sequential. This fork adds deterministic
multiprocessing generation:

```bash
cd parameter_inference
python generate_dataset.py \
  --config data_configs/ligo_default.json \
  --parallel \
  --workers 8 \
  --shard-size 250 \
  --batch-size 1000
```

Important implementation details:

- workers do not write concurrently to the same HDF5 file;
- each worker writes a shard;
- the parent process merges shards in deterministic task order;
- per-waveform seeds are assigned from the parameter index, not from runtime
  completion order;
- fixed mode is the default;
- `--buggy-noise` reproduces the original behavior for controlled comparisons.

Parity checks were run between:

- original GraviBERT sequential buggy generation;
- this fork's sequential buggy generation;
- this fork's parallel buggy generation;
- this fork's sequential fixed generation;
- this fork's parallel fixed generation.

For LIGO, buggy sequential/parallel outputs match the original buggy behavior
exactly on the tested parity case. For ET, the original code can fall back to
unseeded Gaussian noise after PSD-noise failure; therefore exact parity is not
well-defined for the fallback noise array itself, but metadata, clean waveform
content, timing arrays, and this fork's sequential/parallel behavior were
validated.

## 3. Parallel pretraining and fine-tuning

This fork adds PyTorch DistributedDataParallel support to both:

- self-supervised pretraining: `parameter_inference/pretrain.py`;
- supervised training/fine-tuning: `parameter_inference/main.py`.

Single-GPU execution still works:

```bash
cd parameter_inference
python main.py \
  --config configurations/default_config.json \
  --output_dir experiments
```

Single-node DDP example:

```bash
torchrun \
  --standalone \
  --nnodes=1 \
  --nproc_per_node=4 \
  main.py \
  --config configurations/default_config.json \
  --output_dir experiments_ddp
```

Multi-node DDP pretraining example:

```bash
torchrun \
  --nnodes="${NNODES}" \
  --nproc_per_node=4 \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  pretrain.py \
  --config configurations/pretrain_config.json
```

In DDP mode, the configured batch size is per GPU:

```text
global_batch_size = batch_size_per_gpu * world_size
```

Additional details are documented in:

- [DDP_TRAINING.md](DDP_TRAINING.md)
- [H100_OPTIMIZATIONS.md](H100_OPTIMIZATIONS.md)

The H100/DDP path includes optional settings such as BF16 autocast, TF32,
fused AdamW, non-blocking CUDA copies, sharded DDP validation, reduced
GPU-to-CPU metric synchronization, and configurable SyncBatchNorm. These are
performance changes; they do not change the model architecture or training
objective. BF16/TF32 can cause small numerical differences, so exact bitwise
identity with the original FP32 path is not expected.

## 4. Bug-impact performance study

The bug has different observable consequences in the two detector paths, so it
cannot be studied with one common fixed-versus-buggy comparison:

- **LIGO:** a triggered tuple is dropped. The experiment therefore measures
  dataset attrition, dataset size, and parameter-space coverage.
- **ET:** a triggered tuple is retained with fallback Gaussian noise. The
  experiment can directly compare PSD-coloured noise with the fallback while
  holding dataset membership and parameter tuples fixed.

The updated study uses ten paired training seeds (`42` through `51`). Training
seed is the experimental unit; individual test waveforms are not treated as
independent training replicates. Reported intervals are 95% paired intervals,
and the reported p-values are two-sided exact sign-flip p-values.

### Shared training and evaluation protocol

Both detector studies use the same training profile for every condition:

| Setting | Value |
|---|---|
| Pretraining | 200 epochs |
| Fine-tuning | 120 epochs |
| Parallelism | one model on four GPUs with DDP |
| Batch size | 62 per GPU, global batch 248 |
| Data loading | 4 workers per GPU process |
| Numeric profile | deterministic BF16 AMP |
| Runtime settings | SyncBatchNorm, fused AdamW, `zero_grad(set_to_none=True)`, DDP gradient bucket views |
| External evaluation | deterministic, no MC dropout |

Each model uses the train and validation splits belonging to its own data
condition in **both** pretraining and fine-tuning. The validation split controls
checkpoint selection. All models for a detector are then evaluated on exactly
the same fixed test split and predefined fixed-test subsets. Pairing the same
training seed across conditions reduces optimization noise in each contrast.

### LIGO: bug-induced tuple attrition

#### LIGO dataset setup

The fixed LIGO generator produced `104625` waveforms. The buggy generator saved
`95262` waveforms and dropped `9363` tuples (`8.95%`) after the PyCBC failure.
The fixed data was split once with split seed 42:

```text
fixed train: 83700
fixed val:   10462
fixed test:  10463
```

Three fixed-data conditions identify different parts of the attrition effect:

| Dataset | Meaning | Train | Val |
|---|---|---:|---:|
| P1 | complete fixed dataset | 83700 | 10462 |
| P2 | random fixed size-control, with the same size as P3 | 76190 | 9556 |
| P3 | fixed waveforms for the exact tuples that survived buggy generation | 76190 | 9556 |

No retained-buggy fourth condition is constructed for LIGO. When the bug is
triggered, the tuple is absent rather than stored with a buggy waveform. For a
surviving tuple, the failing path was not triggered. Consequently, LIGO can
identify the impact of missing data and missing parameter coverage, but not a
fixed-versus-buggy waveform effect for the dropped tuples.

The common fixed test split was also divided by buggy-generation outcome:

| Subset | Meaning | Count |
|---|---|---:|
| T_ok | tuples also present in the buggy dataset | 9516 |
| T_fail | tuples dropped by buggy generation | 947 |

#### LIGO model and contrast setup

| Model | Pretraining | Fine-tuning | Purpose |
|---|---|---|---|
| M1 | P1, independently for each seed | P1 train/val | full-data reference |
| M2 | P2, independently for each seed | P2 train/val | dataset-size control |
| M3 | P3, independently for each seed | P3 train/val | size plus selection/coverage |
| M3C | one P3 pretraining checkpoint from seed 42 | P3 train/val for all ten fine-tuning seeds | conditional fine-tuning-variance control |

The primary paired contrasts are:

- `M2 - M1`: effect of reducing the number of training examples;
- `M3 - M2`: additional effect of selecting the exact tuples that survive the
  bug, after controlling dataset size;
- `M3 - M1`: total effect of the observed buggy-dataset attrition.

M3C is not another data condition. It holds the pretrained checkpoint fixed to
help diagnose whether run-to-run variation arises during pretraining or
fine-tuning.

#### LIGO ten-seed results

Full fixed-test MAE, reported as across-seed mean ± sample standard deviation:

| Model | mass1 MAE | mass2 MAE | ef MAE | d MAE |
|---|---:|---:|---:|---:|
| M1 | 2.2443 ± 0.1445 | 2.0236 ± 0.0983 | 0.017733 ± 0.000553 | 28.4567 ± 1.4883 |
| M2 | 2.3492 ± 0.2252 | 2.1695 ± 0.2040 | 0.017954 ± 0.000911 | 30.4921 ± 3.1955 |
| M3 | 2.3939 ± 0.1144 | 2.1817 ± 0.0840 | 0.017966 ± 0.000458 | 30.7977 ± 1.6407 |
| M3C | 2.2751 ± 0.0892 | 2.0769 ± 0.0629 | 0.017858 ± 0.000486 | 29.5828 ± 1.0294 |

Positive paired percentage change means the comparison model has higher MAE
and is worse:

| Contrast | Metric | Mean paired change | 95% CI | Worse seeds | Exact p |
|---|---|---:|---:|---:|---:|
| M2 − M1: size | mass1 MAE | +5.20% | [-4.23%, +14.63%] | 8/10 | 0.2930 |
| M2 − M1: size | mass2 MAE | +7.62% | [-1.59%, +16.84%] | 8/10 | 0.1191 |
| M2 − M1: size | ef MAE | +1.40% | [-3.65%, +6.46%] | 7/10 | 0.5859 |
| M2 − M1: size | d MAE | +7.49% | [-1.92%, +16.91%] | 8/10 | 0.1113 |
| M3 − M2: selection | mass1 MAE | +2.51% | [-3.01%, +8.04%] | 6/10 | 0.4180 |
| M3 − M2: selection | mass2 MAE | +1.23% | [-4.86%, +7.33%] | 6/10 | 0.8223 |
| M3 − M2: selection | ef MAE | +0.25% | [-3.13%, +3.64%] | 4/10 | 0.9609 |
| M3 − M2: selection | d MAE | +1.98% | [-6.40%, +10.37%] | 6/10 | 0.7656 |
| M3 − M1: total attrition | mass1 MAE | +7.17% | [+0.04%, +14.30%] | 7/10 | 0.0547 |
| M3 − M1: total attrition | mass2 MAE | +8.08% | [+2.80%, +13.37%] | 9/10 | 0.0078 |
| M3 − M1: total attrition | ef MAE | +1.46% | [-2.44%, +5.36%] | 5/10 | 0.4453 |
| M3 − M1: total attrition | d MAE | +8.48% | [+2.86%, +14.11%] | 8/10 | 0.0078 |

The total attrition contrast provides evidence of worse `mass2` and distance
MAE, with a similar but weaker `mass1` trend. No consistent effective-spin
effect was detected. The size-only estimates point in the same direction but
remain imprecise, while the controlled `M3 - M2` selection contrast is small
and its intervals all cross zero. The present experiment therefore does **not**
support attributing the total degradation specifically to parameter-space
selection rather than reduced dataset size.

The estimated extra `T_fail` penalty for `M3 - M2` was `+3.97` percentage
points for `mass1` and `+3.76` points for `mass2`, but their intervals
(`[-0.55, +8.49]` and `[-0.75, +8.26]`) cross zero. This is a directional hint,
not conclusive evidence that degradation is stronger on dropped tuples.

M3 had larger across-seed variation than M3C for `mass1`, `mass2`, and distance
(variance ratios `1.65`, `1.79`, and `2.54`), but not for effective spin
(`0.89`). This suggests that pretraining contributes to variability in several
targets. M3C is conditional on one seed-42 pretrained checkpoint, so its
variance cannot be mechanically subtracted from M3 variance or interpreted as
a complete decomposition of training randomness.

### ET: fixed PSD noise versus Gaussian fallback

#### ET dataset and model setup

Both ET generators saved all `104625` requested tuples. The paired preparation
matched the fixed and buggy records by tuple ID and applied the same split
indices to both conditions:

| Dataset | Noise condition | Train | Val |
|---|---|---:|---:|
| P_fixed | corrected PSD-coloured noise | 83700 | 10462 |
| P_buggy | original behavior, including Gaussian fallback | 83700 | 10462 |

The bug triggered fallback for `10450/104625` tuples (`9.99%`): `8378` train,
`1014` validation, and `1058` test tuples. The common fixed test set contains:

| Subset | Meaning | Count |
|---|---|---:|
| T_ok | tuples for which buggy PSD generation succeeds | 9405 |
| T_fallback | tuples for which buggy generation uses Gaussian fallback | 1058 |

The two ET models use the same tuple membership and split indices:

| Model | Pretraining | Fine-tuning | Testing |
|---|---|---|---|
| MF | P_fixed train/val | P_fixed train/val | common P_fixed test |
| MB | P_buggy train/val | P_buggy train/val | common P_fixed test |

Unlike LIGO, `MB - MF` is a direct end-to-end fixed-versus-buggy noise
comparison because no tuple is removed.

#### ET ten-seed results

Full fixed-test MAE, reported as across-seed mean ± sample standard deviation:

| Model | mass1 MAE | mass2 MAE | ef MAE | d MAE |
|---|---:|---:|---:|---:|
| MF | 2.4429 ± 0.1235 | 2.2356 ± 0.0864 | 0.018421 ± 0.000530 | 655.141 ± 34.357 |
| MB | 2.4106 ± 0.1080 | 2.2110 ± 0.1008 | 0.018296 ± 0.000249 | 641.043 ± 41.699 |

For `MB - MF`, positive change would mean that training on buggy/fallback data
is worse:

| Metric | Mean absolute Δ | 95% CI | Mean paired change | Worse seeds | Exact p |
|---|---:|---:|---:|---:|---:|
| mass1 MAE | -0.0324 | [-0.1239, +0.0592] | -1.17% | 4/10 | 0.4336 |
| mass2 MAE | -0.0246 | [-0.1333, +0.0842] | -0.92% | 4/10 | 0.6055 |
| ef MAE | -0.000126 | [-0.000581, +0.000329] | -0.60% | 4/10 | 0.5410 |
| d MAE | -14.10 | [-57.19, +29.00] | -1.83% | 4/10 | 0.4707 |

The point estimates slightly favor MB, but every interval crosses zero and the
direction is inconsistent across seeds. The `T_fallback - T_ok` interaction is
also inconclusive: the extra fallback penalties were `-1.30`, `-1.09`, `-0.13`,
and `+0.42` percentage points for `mass1`, `mass2`, effective spin, and distance,
respectively, with every interval crossing zero and every exact p-value at
least `0.40`.

The ET study therefore finds **no detectable performance degradation** from
the original Gaussian fallback under this ten-seed setup. This does not prove
that the effect is exactly zero; effects inside the reported intervals remain
possible, but this experiment did not resolve them beyond training-seed
variability.

### Combined conclusion

The PyCBC bug changes the two detector datasets in fundamentally different
ways. For LIGO, dropping about 9% of the tuples is associated with worse mass2
and distance inference, although this experiment cannot cleanly separate the
loss of sample count from the loss of parameter coverage. For ET, retaining the
same tuples but replacing PSD-coloured noise with Gaussian fallback on about
10% of them produced no detectable downstream degradation.

These performance results do not make the buggy behavior acceptable. The fix
is still required for physical correctness, consistent noise statistics,
dataset reproducibility, and a common interpretation across detector paths.

Before aggregation, every expected seed/condition result was checked for a
complete training record, finite metrics, the intended data condition, and the
same fixed-test paths. The paired contrasts then used training seed—not test
waveform—as the experimental unit.

## 5. Reproduction outline

The public commands below cover the repository's fixed and compatibility data
generation paths. Cluster scheduling, campaign bookkeeping, timing probes, and
result-aggregation utilities were specific to the experiment environment and
are intentionally not part of the public interface.

Generated HDF5 files and trained checkpoints are not stored in this repository.
The intended reproducibility target is the controlled methodology and paired
statistics. DDP/BF16 results need not be bitwise identical across different
GPU, CUDA, cuDNN, PyTorch, or PyCBC stacks.

The examples below use these generic paths:

```bash
export REPO_ROOT=/path/to/GraviBERT-integrated
export PARAM_DIR="$REPO_ROOT/parameter_inference"
export DATA_ROOT=/path/to/gravibert_bug_impact_data

export LIGO_ROOT="$DATA_ROOT/ligo"
export LIGO_FIXED_RAW="$LIGO_ROOT/fixed_raw"
export LIGO_BUGGY_RAW="$LIGO_ROOT/buggy_raw"
export LIGO_FIXED_SPLITS="$LIGO_ROOT/fixed_splits_seed42"
export LIGO_P_DATA="$LIGO_ROOT/P1_P3"
export LIGO_TEST_SUBSETS="$LIGO_ROOT/fixed_test_buggy_presence_subsets"

export ET_ROOT="$DATA_ROOT/et"
export ET_FIXED_RAW="$ET_ROOT/fixed_raw"
export ET_BUGGY_RAW="$ET_ROOT/buggy_raw"
export ET_PAIRED="$ET_ROOT/paired_splits_seed42"
```

### Generate fixed and compatibility datasets

Both conditions for a detector must use the same data configuration and
`random_seed_base`. Fixed mode is the default. The LIGO compatibility run needs
`--allow-skips` because triggered tuples are intentionally absent:

```bash
cd "$PARAM_DIR"

python generate_dataset.py \
  --config data_configs/ligo_default.json \
  --output "$LIGO_FIXED_RAW" \
  --parallel --workers 8 --shard-size 250 --batch-size 1000

python generate_dataset.py \
  --config data_configs/ligo_default.json \
  --output "$LIGO_BUGGY_RAW" \
  --buggy-noise --allow-skips \
  --parallel --workers 8 --shard-size 250 --batch-size 1000

python generate_dataset.py \
  --config data_configs/et_default.json \
  --output "$ET_FIXED_RAW" \
  --parallel --workers 8 --shard-size 250 --batch-size 1000

python generate_dataset.py \
  --config data_configs/et_default.json \
  --output "$ET_BUGGY_RAW" \
  --buggy-noise \
  --parallel --workers 8 --shard-size 250 --batch-size 1000
```

Do not reuse an existing output directory unless deliberately using the
generator's explicit overwrite option.

### Prepare the LIGO attrition conditions

Split the complete fixed dataset once with seed 42:

```bash
cd "$PARAM_DIR"
python split_dataset.py \
  --input_file "$LIGO_FIXED_RAW/waveforms.h5" \
  --output_dir "$LIGO_FIXED_SPLITS" \
  --seed 42
```

Create the fixed-full, fixed-size-control, and fixed-survivor-matched
conditions:

```bash
cd "$REPO_ROOT"
python scripts/prepare_bug_impact_datasets.py \
  --fixed-train-h5 "$LIGO_FIXED_SPLITS/train.h5" \
  --fixed-val-h5 "$LIGO_FIXED_SPLITS/val.h5" \
  --fixed-test-h5 "$LIGO_FIXED_SPLITS/test.h5" \
  --buggy-h5 "$LIGO_BUGGY_RAW/waveforms.h5" \
  --output-dir "$LIGO_P_DATA" \
  --seed 42
```

The LIGO preparation produces only the three scientifically meaningful
conditions:

```text
$LIGO_P_DATA/P1_fixed_full
$LIGO_P_DATA/P2_fixed_size_control
$LIGO_P_DATA/P3_fixed_matched_to_buggy
```

Create the common fixed-test `T_ok` and `T_fail` subsets:

```bash
python scripts/split_fixed_test_by_buggy_presence.py \
  --fixed-test-h5 "$LIGO_FIXED_SPLITS/test.h5" \
  --buggy-h5 "$LIGO_BUGGY_RAW/waveforms.h5" \
  --output-dir "$LIGO_TEST_SUBSETS"
```

### Prepare the paired ET conditions

The ET conditions were prepared by first verifying that the fixed and buggy
raw files had identical waveform IDs, physical parameter tuples, and time
grids. A single seed-42 permutation was then applied to both files to create
identical 80/10/10 train/validation/test membership. Test examples whose fixed
and buggy `noise_signal` arrays were bitwise identical formed `T_ok`; all other
examples formed `T_fallback`. This produced the paired `P_fixed` and `P_buggy`
conditions summarized in Section 4.

### Train the ten-seed conditions

For every detector condition and seed `42–51`, pretraining and fine-tuning used
the public configuration-driven entry points. On a four-GPU machine, the
corresponding generic launch form is:

```bash
cd "$PARAM_DIR"
torchrun --standalone --nproc_per_node=4 pretrain.py \
  --config /path/to/condition_pretrain_config.json
torchrun --standalone --nproc_per_node=4 main.py \
  --config /path/to/condition_finetune_config.json
```

Each configuration must implement the shared profile in Section 4, point its
train and validation paths to the model's own condition, and use the common
fixed test paths for that detector. The fine-tuning configuration must point to
the matching completed pretrained checkpoint. The reported aggregation then
pairs conditions by seed and computes the contrasts defined in Section 4.

## 6. Installation

From `parameter_inference`:

```bash
pip install -r requirements.txt
```

The code depends on PyTorch, PyCBC, LALSuite, h5py, NumPy, SciPy, pandas,
scikit-learn, matplotlib, and tqdm. GPU training requires a CUDA-enabled
PyTorch installation compatible with the target machine or cluster.

The pinned requirements reflect the environment used for the experiments in
this fork, including `PyCBC==2.9.0` and `torch==2.5.1+cu121`. If your cluster
uses a different CUDA stack, install the matching PyTorch wheel for that system
instead of blindly using the pinned CUDA build.

`PyCBC==2.9.0` predates the fix merged in
[gwastro/pycbc#5386](https://github.com/gwastro/pycbc/pull/5386), so the local
exact-length mitigation remains active in this environment. A newer PyCBC
release that contains the merged fix should no longer exhibit the upstream
rounding failure, although the local implementation should still be tested
before changing the project pin. Conversely, reproducing the historical
`--buggy-noise` conditions from Section 4 requires a pre-fix PyCBC version: once
the upstream fix is present, that call path will no longer fail, drop LIGO
tuples, or trigger ET fallback for this rounding bug.

## 7. Key files

- `reproduce_pycbc_length_bug.py`: minimal numerical reproduction of the
  PyCBC length-truncation issue.
- `parameter_inference/noise_data_gen_v2.py`: fixed/default and
  buggy-compatible noise generation.
- `parameter_inference/generate_dataset.py`: dataset generation entry point.
- `parameter_inference/pretrain.py`: self-supervised pretraining entry point.
- `parameter_inference/main.py`: supervised training, fine-tuning, and testing
  entry point.
- `scripts/prepare_bug_impact_datasets.py`: creates the LIGO P1, P2, and P3
  attrition conditions.
- `scripts/split_fixed_test_by_buggy_presence.py`: creates the T_ok/T_fail
  fixed-test subsets for LIGO.
- `NOTICE`: attribution for the original GraviBERT authors and this fork's
  modifications.

## 8. License and attribution

This repository is a modified fork of the original
[GraviBERT](https://github.com/GraviBERT/GraviBERT) repository.

The original code is MIT-licensed and the original copyright notice is
preserved in `LICENSE`:

```text
Copyright (c) 2025 Martin Benedikt & Ippocratis D. Saltas
```

Additional modifications in this fork are attributed in `NOTICE`:

```text
Copyright (c) 2026 Soulaymane Loukili
```

The fork remains distributed under the MIT License. The original authors'
copyright notice should not be removed.

## 9. Scientific-use note

For new data generation, use the fixed default behavior. Use `--buggy-noise`
only for reproducibility studies of the original behavior and only with a
pre-fix PyCBC version if the rounding failure itself must be reproduced.

For LIGO, do not construct a retained-buggy fourth condition: a triggered tuple
is dropped and has no buggy waveform to compare. Report `M2 - M1` as the
dataset-size contrast, `M3 - M2` as the controlled selection/coverage contrast,
and `M3 - M1` as total attrition. T_ok/T_fail is a predefined subgroup
interaction, not an independent replication.

For ET, use the paired `MB - MF` comparison because both conditions contain the
same tuples and split indices. Train and validate each model only on its own
condition, evaluate both on the same fixed test files, and pair results by
training seed. Treat the training seed—not individual test examples—as the
experimental unit, and report effect sizes, intervals, direction consistency,
and the exact paired test rather than a single-run difference.
