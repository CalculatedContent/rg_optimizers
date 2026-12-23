# rg_optimizers

Research implementations of optimizer extensions motivated by the WeightWatcher
spectral renormalization-group program. The repository keeps the unmodified
reference baselines separate from every RG intervention so optimizer claims can
be tested against strong, restartable, statistically controlled experiments.

## Mean alpha versus test perplexity

Each point represents one released final checkpoint. All figures use the same tail-adjusted confidence weighting, **Σ(w α) / Σw**, with **w = k/N**. Here k counts fitted tail eigenvalues and N is the larger matrix dimension. Only valid fits enter each mean. K + Q pools the two projections across blocks. The whole-model mean counts each original weight matrix once, including embeddings and output heads, without adding split projections.

![Slope-MP weighted alpha versus WikiText-2 test perplexity for DataDecide and Pythia](data/weightwatcher_ladders/2026-12-23/plots/slope_mp.png)

![WWFit MLE weighted alpha versus WikiText-2 test perplexity for DataDecide and Pythia](data/weightwatcher_ladders/2026-12-23/plots/mle.png)

[Plotted values and fit counts](data/weightwatcher_ladders/2026-12-23/plots/alpha_vs_perplexity.csv) · [Reproduce the plots](data/weightwatcher_ladders/2026-12-23/plots/plot_alpha.py) · [Checkpoint data](data/weightwatcher_ladders/2026-12-23/)

### TinyStories base and instruction models

Across seven base releases, pooled K + Q α and WikiText-2 test perplexity have Spearman ρ = 0.71 for Slope-MP and 0.57 for WWFit MLE. Across seven instruction-labeled releases the corresponding values are 0.36 and 0.54. Neither estimator ranks every checkpoint correctly. The groups share two sets of measured weights.

![TinyStories Slope-MP weighted alpha versus WikiText-2 test perplexity by projection and release group](data/weightwatcher_ladders/2026-12-23/tinystories/slope_mp.svg)

![TinyStories WWFit MLE weighted alpha versus WikiText-2 test perplexity by projection and release group](data/weightwatcher_ladders/2026-12-23/tinystories/mle.svg)

[Methods and coverage](data/weightwatcher_ladders/2026-12-23/tinystories/) · [112 plotted values](data/weightwatcher_ladders/2026-12-23/tinystories/alpha_vs_perplexity.csv) · [38 excluded fits](data/weightwatcher_ladders/2026-12-23/tinystories/invalid_fits.csv) · [Matrix tables](data/weightwatcher_ladders/2026-12-23/tinystories/results/)

## December 2026 NanoGPT optimization runs

We are tuning small-batch SGD with momentum on stock GPT-2 Small and FineWeb. The finalist runs for 10.255B tokens against the published AdamW target. Each campaign archives its validation curve and per-layer WeightWatcher measurements. [Run folder and launch instructions](baseline/experiments/stock_gpt2_sgdm_december_20261204/README.md) · [Results index](baseline/experiments/stock_gpt2_sgdm_december_20261204/results/README.md)

## nanoGPT speedrun: repeated-seed comparison

For the **latest leaderboard implementation**, see the separate
[October 6, 2026 pinned modded-nanogpt experiment](baseline/experiments/nanogpt_leaderboard_2026_10_06/README.md).
It preserves the current CUDA/8-H100 record source, including its 65B sparse
n-gram table and ANVIL optimizer. It is not stock GPT-2 and is not a TPU port.

[Dedicated experiment folder, audited configuration and results](baseline/experiments/stock_gpt2_fineweb_muonclip_adamw/README.md).
New TPU and cloud outputs live under `gpt2small/stock_gpt2_fineweb_muonclip_adamw/`.
The code is configured for the pinned baseline; live TPU execution still requires
its full-model preflight.


Use `python3 baseline/gpt2_small/speedrun.py plan` for the fixed-recipe
MuonClip/AdamW comparison using the **unchanged upstream GPT-2 Small (124,439,808 parameters)**:
12 blocks, 12 heads, width 768, context 1024. Three matched seeds per optimizer, 19,560 updates each,
raw/clipped WeightWatcher spectra and validation token error every 250 updates.
The [pinned original GPT-2/FineWeb baseline](baseline/gpt2_small/muon_speedrun/BENCHMARK.md) uses 700 warmup updates, cosine decay and global gradient clipping at 1.0; MuonClip is an explicit optimizer substitution.
[Protocol, launch instructions and seed-level statistics](baseline/gpt2_small/muon_speedrun/REPEATED_SEEDS.md).
[Architecture audit and every matrix dimension](baseline/gpt2_small/STOCK_ARCHITECTURE.md).
The current paired-run configuration uses the standard architecture; the historical modified
six-head speedrun and one-head experiments remain separately identified.

## Baseline status

The baseline suite has completed a recipe audit, an executable audit, and a
second technical qualification pass.

| Status | Meaning |
|---|---|
| **Implementation-qualified** | Source, notebooks, checkpoint recovery, RNG isolation, validation selection, WeightWatcher integration, and bounded CPU preflights are covered by automated tests. |
| **Source-backed center settings committed** | Every optimizer has a defensible architecture-specific learning rate, warm-up, decay, weight decay, initialization, and parameter partition. |
| **Final empirical qualification still required** | A committed center is promoted to the frozen “best baseline” only after the bounded validation-only search in [`baseline/FINAL_BASELINE_QUALIFICATION.md`](baseline/FINAL_BASELINE_QUALIFICATION.md). |
| **Protected tests remain protected** | Test metrics are monitoring-only and never select hyperparameters, schedules, stopping points, or best checkpoints. |

The full audit trail is in:

- [`baseline/BASELINE_RECIPE_AUDIT.md`](baseline/BASELINE_RECIPE_AUDIT.md)
- [`baseline/BASELINE_EXECUTION_REVIEW.md`](baseline/BASELINE_EXECUTION_REVIEW.md)
- [`baseline/FINAL_TECHNICAL_AUDIT.md`](baseline/FINAL_TECHNICAL_AUDIT.md)
- [`baseline/FINAL_BASELINE_QUALIFICATION.md`](baseline/FINAL_BASELINE_QUALIFICATION.md)

## Reference baseline suite

| Baseline | Data | Model | Optimizer controls | Main entry point |
|---|---|---|---|---|
| **MNIST / MLP3** | Fixed 55k optimization / 5k validation split; official 10k test monitoring-only | `784 → 512 → 512 → 10`, ReLU | SGD + Nesterov, AdamW, Muon + auxiliary AdamW | [`baseline/notebooks/MNIST_MLP3_Baseline_Comparison.ipynb`](baseline/notebooks/MNIST_MLP3_Baseline_Comparison.ipynb) |
| **CIFAR-10 / small ViT** | Fixed 45k optimization / 5k validation split; official 10k test monitoring-only | 4×4 patches, width 192, 6 blocks, 3 heads | SGD + Nesterov, AdamW, Muon + auxiliary AdamW | [`baseline/notebooks/CIFAR10_ViT_Optimizer_Baselines.ipynb`](baseline/notebooks/CIFAR10_ViT_Optimizer_Baselines.ipynb) |
| **One-head nanoGPT / FineWeb-Edu** | Pinned FineWeb-Edu `sample-10BT`; exact document-disjoint 80M / 1M / 1M GPT-2-BPE splits | 1 block, 1 head, width 128, context 256 | SGD + Nesterov, AdamW, Muon + auxiliary AdamW | [`baseline/nanogpt_one_head/README.md`](baseline/nanogpt_one_head/README.md) |
| **nanochat d12** | Native pinned nanochat corpus and tokenizer pipeline | 12 layers, width 768, context 2048 | Native nanochat Muon + AdamW recipe | [`baseline/notebooks/NanoChat_D12_Reference_Baseline.ipynb`](baseline/notebooks/NanoChat_D12_Reference_Baseline.ipynb) |
| **nanochat mac_d4** | Separately cached reduced nanochat preparation | 4 layers, width 256, context 512 | Same pinned upstream Muon + AdamW mathematics | Same notebook; selected automatically on MPS/CPU |

`nanochat d12` and `nanochat mac_d4` are different baseline versions. A Mac
`mac_d4` result must never be reported as a d12 result.

## Quick start

From a fresh clone:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e './baseline[experiment]'
jupyter lab baseline/notebooks
```

Put generated data and runs beneath an explicit experiment root. The dated
one-head nanoGPT campaign enforces a `/tmp` root and redirects third-party
caches there as well:

```bash
export RG_BASELINE_EXPERIMENT_ROOT="/tmp/rg-optimizer-baselines"
export RG_BASELINE_DATA_DIR="$RG_BASELINE_EXPERIMENT_ROOT/data"
export RG_BASELINE_RUN_ROOT="$RG_BASELINE_EXPERIMENT_ROOT/runs"
```

### Recommended notebook order

MNIST:

```text
baseline/notebooks/MNIST_MLP3_SGD_Momentum_Baseline.ipynb
baseline/notebooks/MNIST_MLP3_AdamW_Baseline.ipynb
baseline/notebooks/MNIST_MLP3_SGD_Momentum_Muon_Baseline.ipynb
baseline/notebooks/MNIST_MLP3_Baseline_Comparison.ipynb
```

CIFAR-10 ViT:

```text
baseline/notebooks/CIFAR10_ViT_Optimizer_Baselines.ipynb
```

One-head nanoGPT:

```bash
cd baseline/experiments/nanogpt_one_head_2026_08_21_baseline
export RG_NANOGPT_EXPERIMENT_ROOT="/tmp/rg-nanogpt-one-head-20260821"
mkdir -p "$RG_NANOGPT_EXPERIMENT_ROOT"/{cache/{home,pip,xdg/{cache,config,data,state},matplotlib},tmp}
export HOME="$RG_NANOGPT_EXPERIMENT_ROOT/cache/home"
export PIP_CACHE_DIR="$RG_NANOGPT_EXPERIMENT_ROOT/cache/pip"
export XDG_CACHE_HOME="$RG_NANOGPT_EXPERIMENT_ROOT/cache/xdg/cache"
export XDG_CONFIG_HOME="$RG_NANOGPT_EXPERIMENT_ROOT/cache/xdg/config"
export XDG_DATA_HOME="$RG_NANOGPT_EXPERIMENT_ROOT/cache/xdg/data"
export XDG_STATE_HOME="$RG_NANOGPT_EXPERIMENT_ROOT/cache/xdg/state"
export MPLCONFIGDIR="$RG_NANOGPT_EXPERIMENT_ROOT/cache/matplotlib"
export TMPDIR="$RG_NANOGPT_EXPERIMENT_ROOT/tmp"
python -m pip install -e ../../nanogpt_one_head
python scripts/run_experiment.py doctor --device mps
python scripts/run_experiment.py prepare
caffeinate -dimsu python scripts/run_experiment.py run --device mps
```

The full protocol, exact commands, reporting contract, and honest results ledger
are in the [dated experiment folder](baseline/experiments/nanogpt_one_head_2026_08_21_baseline/README.md).

nanochat:

```text
baseline/notebooks/NanoChat_D12_Reference_Baseline.ipynb
```

The nanochat notebook runs a real pinned model/optimizer preflight before the
large data preparation or training campaign.

## Final reference recipes

### MNIST / MLP3

The two hidden ReLU layers use fan-in Kaiming-uniform initialization, the
classifier uses Xavier-uniform initialization, and all biases start at zero.
Warm-up and cosine decay are applied before every optimizer update.

| Optimizer | Peak LR | LR floor | Warm-up | Other settings |
|---|---:|---:|---:|---|
| SGD + Nesterov | 0.05 | 5e-4 | 2 epochs | momentum 0.90, matrix WD 1e-4 |
| AdamW | 1e-3 | 1e-5 | 1 epoch | betas (0.90, 0.999), matrix WD 1e-2 |
| Muon matrices | 0.02 | 0.002 | 2 epochs | momentum 0.95, Nesterov, 5 Newton–Schulz steps, WD 0.01 |
| Auxiliary AdamW | 3e-4 | 3e-5 | 2 epochs | betas (0.90, 0.95), matrix WD 0.01 |

Muon acts on `fc1.weight` and `fc2.weight`; the classifier and biases use
auxiliary AdamW. The historical result-directory key `sgd_momentum_muon` is
retained only for compatibility.

### CIFAR-10 / small ViT

The final public runtime is `rg_baselines.vit_final`. The reference uses 300
epochs, LayerNorm epsilon `1e-6`, fan-in patch-projection initialization,
stochastic depth 0.10, RandAugment, color jitter, random erasing, mixup, CutMix,
label smoothing, and gradient clipping.

| Optimizer | Warm-up start | Peak LR | LR floor | Warm-up |
|---|---:|---:|---:|---:|
| SGD + Nesterov | 1e-3 | 0.10 | 0.001 | 5 epochs |
| AdamW | 1e-6 | 1.25e-4 | 1e-5 | 5 epochs |
| Muon matrices | 2e-4 | 0.02 | 0.002 | 5 epochs |
| Auxiliary AdamW | 3e-6 | 3e-4 | 3e-5 | 5 epochs |

The schedule is explicit warm-up → cosine decay → ten-epoch cooldown at the
nonzero LR floor. Validation loss selects `checkpoint_best.pt`.

### One-head nanoGPT / FineWeb-Edu

Protocol v3 uses an 80M-token training corpus, 1M-token validation and test
corpora, 9,766 optimizer steps, and eight evenly spaced reporting and
WeightWatcher checkpoints. All optimizers and seeds use the same 64 fixed
validation batches, 64 fixed test batches, and 64 held-out BLEU continuations.

| Optimizer | Peak LR | LR floor | Warm-up |
|---|---:|---:|---:|
| SGD + Nesterov | 0.05 | 0.005 | 10% of updates |
| AdamW | 6e-4 | 6e-5 | 1% of updates |
| Muon matrices | 0.02 | 0.002 | 5% of updates |
| Auxiliary AdamW | 3e-4 | 3e-5 | 5% of updates |

The prepared corpus is accepted only when dataset identity, pinned revision,
exact token counts, byte counts, and SHA-256 hashes match the configuration.
The LR logged at a checkpoint is the LR used by the update that produced it.

### nanochat

The canonical d12 baseline is pinned to upstream commit:

```text
92d63d4e8bb4df75c3b71618f31ddde2378b2bcd
```

The d12 run keeps upstream initialization, model-size-derived token horizon and
batch size, Muon/AdamW parameter groups, separate learning rates, 40-step
warm-up, long warmdown, momentum schedule, and weight-decay schedule. CUDA keeps
model and fused-optimizer compilation. MPS/CPU uses identical optimizer
mathematics in eager mode and enables fallback for isolated unsupported MPS
operations. Runtime policy, device, process count, profile, and compile policy
are fingerprinted to prevent incompatible result reuse.

## Measurements and statistical contract

Every applicable baseline records:

- train, validation, and monitoring-only test loss and accuracy;
- perplexity and fixed-continuation BLEU for language models;
- optimizer learning-rate trajectories and update diagnostics;
- per-layer or per-matrix WeightWatcher metrics;
- latest, validation-best, final, and periodic restart checkpoints;
- three independent complete runs with two-sided 95% Student-t intervals.

The unit of replication is a complete training run. Layers, blocks, matrices,
checkpoints, minibatches, and fit points are repeated measurements—not extra
replicates.

Strict spectral analysis uses the pinned dependency `weightwatcher==0.7.7` and
requires direct finite output from:

```python
watcher.analyze(
    ERG=True,
    randomize=True,
    ...
)
```

Required outputs include `alpha`, `ERG_gap`, and `num_traps`. No fallback alpha,
proxy trap count, or fabricated ERG gap is accepted.

## Calling a baseline “best”

The committed values above are strong source-backed centers. They become frozen
best baselines only after the bounded qualification protocol:

1. screen the preregistered neighborhood using validation data only;
2. run the finalists with the complete five-seed protocol;
3. select the lowest mean best-validation loss;
4. write the full winning configuration and evidence to a lock file;
5. inspect protected-test comparisons only after the lock exists.

The qualification implementation is
[`baseline/rg_baselines/qualification.py`](baseline/rg_baselines/qualification.py).
A lock records:

```text
protected_test_used_for_selection: false
```

## Automated validation

```bash
cd baseline
PYTHONPATH=. python -m unittest discover -s tests -v

cd nanogpt_one_head
PYTHONPATH=src pytest -q
```

GitHub Actions also compiles all baseline Python sources, parses every notebook
code cell, exercises optimizer update paths and checkpoint recovery, runs a real
WeightWatcher integration test, and executes a pinned nanochat CPU
model/optimizer preflight. These bounded tests do not replace the full
long-horizon target-hardware campaigns.

## Optimizer variants

The authoritative cross-package catalog is
[`OPTIMIZER_VARIANTS.md`](OPTIMIZER_VARIANTS.md). It covers all seven
independent optimizer experiment folders and keeps the following concepts
separate:

- the actuator applied to the optimizer flow;
- the ECS, retained support, or spectral geometry used by that actuator;
- the intervention cadence and experimental status; and
- the exact numerator, denominator, and time window of any reported dose.

The map also defines the density-exponent versus rank-order-exponent
correspondence without overloading the Marchenko–Pastur aspect-ratio symbol
`q`, and documents the corrected `wwpgd_local_delta` provenance fields.

`baseline/` contains no RG intervention. Each optimizer package remains an
independent experiment that must be evaluated against the same frozen reference
suite and its own README.

## Portfolio projected-gradient experiment

The independent portfolio-construction experiment is in
[`baseline/experiments/portfolio_pgd`](baseline/experiments/portfolio_pgd). It validates projected
gradient descent against exact KKT and SciPy reference solutions, then exercises nonlinear impact,
factor and sector exposure controls, box constraints, turnover, and gross exposure.

Mac setup and the complete foreground campaign use literal `/tmp`:

```bash
bash baseline/experiments/portfolio_pgd/scripts/setup_mac.sh
bash baseline/experiments/portfolio_pgd/scripts/run_portfolio_pgd_experiment.sh
```

The campaign streams timestamped optimization progress to the terminal and saves the same log plus
CSV/JSON metrics under `/tmp/portfolio-pgd-runs`.
