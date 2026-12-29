# Standard GPT checkpoint collection

[Latest verified coverage](STATUS.md) · [Restart and original run IDs](RUNS.md) · [Models and training runs](models.csv) · [Folders](folders.csv) · [Exceptions](exceptions.csv)

Use one [Actions workflow](../../.github/workflows/ww-standard.yml) and one [collector](campaign.py) for every experiment. Change the plan files only. Record the same code commit for a comparison. This stage collects measurements and flags failures. Averaging, exclusions, correlations and plots belong to later analysis.

## Reusing a measured score for a layer replay

[Pico](pico/README.md) uses the [Pico replay workflow](../../.github/workflows/ww-pico-all.yml) and the shared paired fitter. For this replay, the prior Paloma table supplies the scores. Verify the frozen manifest, model, step and weight checksum before fitting. Store the provenance and any ambiguous step assignments. Run no duplicate inference. If validation fails, record the gap instead of attaching another score. Keep full data, including failed fits and detailed tables, on Hugging Face. Commit only the Markdown result summary to this branch, with a link to the verified archive. This exception leaves the forward-pass requirement and retention policy below unchanged for fresh collections.

## What counts as one experiment?

| Design | Comparison | Plan |
|---|---|---|
| training | More tokens or steps at fixed size | At least five distinct checkpoints per run. Give each seed and recipe a separate model ID. |
| ladder | Increasing parameter count in one model family | One checkpoint per model at comparable training stages. Multiple sizes required. |
| combined | Training runs within a size ladder | Retain size and training progress separately. A size can have just one checkpoint. Apply the five-checkpoint criterion when analyzing a trajectory. |
| panel | Endpoint controls from several families | A single fixed release per model. Compare only compatible groups. |

Keep datasets and training recipes as similar as possible. Record differences in the JSON recipe. Do not pool unrelated runs to reach five. Equal perplexities are allowed. The current scope is autoregressive GPT-style models. Diffusion and world models need separate evaluation definitions.

## Launch

1. Copy [example.csv](example.csv) and [example.json](example.json) to a shared basename here. The example contains eight pinned Dodecahedron checkpoints with WikiText-2 test and validation probes.
2. Keep the CSV header. Each row identifies a family, unique run ID (model), nominal size in millions, repo, pinned main and checkpoint commit (sha), numeric step, unit (step or tokens), revision and context. Use a trailing slash on nonempty subdir. Set raw for supported single-file adapters. For an external tokenizer provide token_repo, token_sha and token_dir. Leave bos blank unless the training protocol specifies a start ID. Use a context dividing 16,384 and shorter than that count.
3. Set design and recipe. A pinned Hugging Face dataset, revision and file are required in `splits.test`. Use UTF-8 text or Parquet with a text column. Add separate validation and training samples when available. Leave unavailable splits null. Never use an unrelated corpus as a substitute for the original training data. Keep evaluation inputs fixed within each run.
4. An ordinary push to `experiment/ww-ladders-1224-all` runs offline checks only. To launch a plan on this branch, use the full push commit message `Run WW PLAN_NAME` with its checked-in basename. Manual dispatch also accepts the basename where the workflow is available. Real collections share one serial queue and run one shard at a time. Each shard has a 330-minute limit.

## Required test perplexity

Every worker first scores the exact checkpoint with its tokenizer and a real forward pass on all 16,384 held-out targets. It checks the disjoint windows, input and label hashes, per-window negative log likelihoods, loss and perplexity. It reuses that test result for reporting. Neither a file listing nor a successful load alone is sufficient.

If loading or evaluation fails, the worker records the reason, writes zero matrix rows and moves to the next checkpoint. It skips effective-rank SVD, both alpha estimators, ERG and traps. The Actions summary counts verified scores, skips, missing workers and checkpoints with matrix results. In `summary.csv`, `preflight` tracks the required test separately from overall `status`. Missing optional data does not block a valid test. Errors in requested optional splits and matrix fits remain visible.

## Measurements and failures

Each worker loads the pinned weights and evaluates 16,384 next-token targets per supplied split in spaced disjoint windows. Perplexity is exp(sum of natural-log negative log likelihoods / targets). This is sampled perplexity. Each record stores window losses, input and label digests, weight and tokenizer provenance, code revision and WeightWatcher commit.

After test perplexity passes, measure every distinct learned 2-D weight in every layer, including token and learned position embeddings, vocabulary heads, auxiliary matrices and packed weights. Shared input and output weights are counted once, with both names retained. One-dimensional biases and normalization scales are vectors. Exclude masks and caches.

Keep all `ww_scope=native` rows for a physical-weight average. Use `ww_role` in Q, K, V, O, up, down and gate for a logical projection average. The latter includes `ww_scope=derived` slices of packed tensors. Never combine a packed parent and its slices in the same average. Use block -1 for global matrices. The record lists expected matrices and aliases before fitting. Summary and coverage compare both estimator rows with this inventory. `inventory_checked` counts covered checkpoints, including flagged fits. Earlier projection-only results stay identifiable and score-only reuse preserves their original scope.

### Multi-estimator protocol

New measurements use [WeightWatcher 0.9.5](https://github.com/CalculatedContent/WeightWatcher/tree/1bdc370e446a772f0c77f62ea8905817bab9ccc9) pinned at `1bdc370e446a772f0c77f62ea8905817bab9ccc9`. Keep the workflow checkout (`WW_REF`), collector (`WW`) and version check synchronized. Validate a new pin against independent calls before adopting it. Historical archives retain their recorded version and fit mode. The restart coverage audit remains pinned to its original 0.9.4 inputs.

After the perplexity gate, call `analyze(pl_package=["ww", "sharp_mp"], all_prefixes=True, svd_method="fast", ERG=True, traps=True, fix_fingers=False, ...)` once per matrix. WWFit MLE and Slope-MP use one full measured Gram spectrum with independent fits. Trap controls use separate randomized spectra with a deterministic seed per block and role. The two trap counts refer to the same observation.

The fast solver keeps the full spectrum. WeightWatcher selects CUDA first, then a local TorchTPU device, then CPU. On our CPU runners, fast and accurate call the same SciPy solver. A compatible accelerator uses float32 for real spectra and can change fitted values. New matrix rows record the requested `ww_svd_method` and selected `ww_svd_backend`. Compare accelerated runs with a CPU reference before pooling results. The power-law fits still run on CPU.

Store two rows keyed by `ww_block`, `ww_role` and `ww_estimator`. Restore the single-estimator column names from `ww_mle_` and `slp_mp_`, including `sharp_mp_*` diagnostics. Preserve all shared fields and both fit statuses. A failed estimator leaves its partner intact. Use only successful finite α > 1 for means, report the valid and expected counts, and keep failed rows in the output. A call-level exception produces two flagged rows. Newly measured records identify `ww_version`, `ww_fit_mode` and `ww_estimators`. Score-only reuse keeps the original spectral provenance.

Use `energy_effective_rank` from the same full spectrum as `gram_effective_rank`. The 0.9.5 PyTorch adapter converts weights to float32 before SVD. Compare direct ranks on those same values. With p proportional to squared singular values, r = exp(−Σ p log p). Report arithmetic and direct Gram-weighted means Σ(r α)/Σr separately by estimator and scope, excluding missing or nonpositive weights from the weighted mean and reporting their count. The temporary one-layer wrapper gives local layer IDs. No eigenvalue arrays, weights or plots are archived.

Checkpoint, split and fit errors are recorded and collection continues. The summary flags incomplete outputs, repeated weight digests, evaluation drift and missing workers. Review ww_error and individual split results during analysis. A failed flag does not discard valid rows. A green workflow means the pipeline executed, not that every measurement succeeded. Invalid plans and infrastructure or storage errors can fail jobs.

## Resuming an interrupted sweep

The [restart manifest](restarts.csv) covers 6,462 unique unfinished entries. It preserves 177 already paired results. No checkpoint identity occurs twice in the restart plans. Each identity consists of a repository, immutable model commit and step or epoch. The [checkpoint table](checkpoints.csv) gives the original plan, replacement run, selected record, score and diagnostic counts.

If earlier spectra exist without a test score, the plan identifies the original `run-attempt/index` in `reuse_from` and supplies the original weight digest in `expected_lfs`. The worker verifies the downloaded weights, runs the same perplexity check and retains the original spectra. A successful score-only record has zero new matrix rows. The coverage script checks both digests and the original checkpoint identity before combining results. All other unfinished entries follow the full perplexity-first workflow. Skips and partial records remain visible.

## Refreshing the repository report

The [coverage workflow](../../.github/workflows/ww-coverage.yml) reads the two manifests and downloads completed collection artifacts. It checks the commit, archive SHA-256, file manifest, per-window loss, input identity and paired estimator rows. It updates only `STATUS.md`, `models.csv`, `folders.csv`, `checkpoints.csv` and `exceptions.csv` on the experiment branch. A report is a snapshot of returned artifacts. An unfinished job can have worker output that has yet to appear in the report.

On this experiment branch the exact push commit message `Refresh WW coverage` requests a snapshot. Use `Refresh WW coverage at queue end` to place the report behind the existing serial collections. These requests start no model evaluations. To reproduce the tables from verified, extracted archives, use a separate subdirectory named `RUNID-ATTEMPT` under `raw/` for each run. From this folder run

```bash
python coverage_report.py --raw raw --out report --restart restarts.csv
```

## Files and retention

- The collection Actions artifact contains summary.csv, the full Zstandard-compressed metrics.parquet, checkpoint subfolders, plan files, package versions and SHA256SUMS. Retention is requested for 90 days, subject to repository policy.
- Each manual run creates a results/ww-standard-RUNID-ATTEMPT branch under results/RUNID-ATTEMPT in this folder. It contains the summary, plans and artifact checksums. records.jsonl and the full metrics.csv are each included when at most 10 MiB. This is a configurable project budget in archive.py. The checksums describe the original artifact.
- Permanent archive: https://huggingface.co/datasets/charlesmartin14/weightwatcher-pretraining-ladders . GitHub Actions uploads each shard under `ww_standard/PLAN/RUNID-ATTEMPT/shards/SHARD/` and the complete collection under `ww_standard/PLAN/RUNID-ATTEMPT/collection/`. Preserve all individual matrix rows, failed fits, checkpoint metadata, scores and checksums. GitHub artifacts and results branches remain fallback copies. The public archive uses the restricted `HF_TOKEN` repository secret, never logged or committed. Upload failures must remain visible. Existing runs need separate backfill; workflow changes apply to new runs.

## Local verification

Use Python 3.12, CPU Torch 2.9.1, requirements.txt and the pinned WeightWatcher checkout on PYTHONPATH as in the workflow. From this folder run

```bash
python -m unittest -v
python campaign.py example matrix
```

[Multi-fit tests](test_multi_fit.py) count observed spectra, compare both estimators on CPU with independent seeded `svd_method="accurate"` calls, check rank against a direct SVD and exercise a failed Slope-MP fit alongside a successful MLE fit.

The collection fixture uses synthetic data, checks known perplexity for three splits and runs real WeightWatcher on six projections and the tied vocabulary matrix with both estimators. Tests exercise packed layouts, learned positions, extra weights, independent heads and missing estimator rows. Negative tests cover missing inputs, exceptions, invalid scores, skipped checkpoints and missing workers. For a local collection run each index emitted by the matrix command with python campaign.py NAME worker INDEX in a fresh working directory containing these files, then run python campaign.py NAME summary. Keep out/ separate for each campaign.

Model loading and evaluation adapt the repository's ww_newfamilies implementation at 632eb8630009a45853b32b9cd630e4a9f0208d08.
