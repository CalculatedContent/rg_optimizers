# Standard GPT checkpoint collection

Use one [Actions workflow](../../.github/workflows/ww-standard.yml) and one [collector](campaign.py) for every experiment. Change the plan files only. Record the same code commit for a comparison. This stage collects measurements and flags failures. Averaging, exclusions, correlations and plots belong to later analysis.

## What counts as one experiment?

| Design | Comparison | Plan |
|---|---|---|
| training | More tokens or steps at fixed size | At least five distinct checkpoints per run. Give each seed and recipe a separate model ID. |
| ladder | Increasing parameter count in one model family | One checkpoint per model at comparable training stages. Multiple sizes required. |
| combined | Training runs within a size ladder | Retain size and training progress separately. A size can have just one checkpoint. Apply the five-checkpoint criterion when analyzing a trajectory. |

Keep datasets and training recipes as similar as possible. Record differences in the JSON recipe. Do not pool unrelated runs to reach five. Equal perplexities are allowed. The current scope is autoregressive GPT-style models. Diffusion and world models need separate evaluation definitions.

## Launch

1. Copy [example.csv](example.csv) and [example.json](example.json) to a shared basename here. The example contains eight pinned Dodecahedron checkpoints and only a validation source. It deliberately flags missing train and test measurements. It is not a complete scientific dataset.
2. Keep the CSV header. Each row identifies a family, unique run ID (model), nominal size in millions, repo, pinned main and checkpoint commit (sha), numeric step, unit (step or tokens), revision and context. Use a trailing slash on nonempty subdir. Set raw for supported single-file adapters. For an external tokenizer provide token_repo, token_sha and token_dir. Leave bos blank unless the training protocol specifies a start ID. Use a context dividing 16,384 and shorter than that count.
3. Set design and recipe. Set splits.train and splits.test to pinned Hugging Face dataset **input** files using the validation object as a template. Use UTF-8 text or Parquet with a text column. Use a documented sample of the actual training data and a separate held-out test set. Add validation if available. Never use an unrelated corpus as a substitute for training data. Keep evaluation inputs fixed within each run. Use separate plans for distinct evaluation protocols.
4. Check in the pair. Once the workflow is on the default branch, select **WeightWatcher checkpoint collection** in Actions, choose the code ref and enter the basename without its extension. A push to the development branch runs only the offline fixture. The manual collection dispatch fans out over up to 128 shards, six concurrent workers. Larger plans reuse workers. Shard timeouts are 330 minutes, so split long campaigns into batches.

## Measurements and failures

Each worker loads the pinned weights and evaluates 16,384 next-token targets per supplied split in spaced disjoint windows. Perplexity is exp(sum of natural-log negative log likelihoods / targets). This is sampled perplexity. Each record stores window losses, input and label digests, weight and tokenizer provenance, code revision and WeightWatcher commit.

Split packed attention according to architecture. Collect Q, K, V, attention output, feed-forward up/down and gate where present. Embeddings, vocabulary heads and norms are outside the block projection set. Run WeightWatcher 0.9.4 at 8fcfe6d1b358b790921ea4e2d8050686bf1963d6 with accurate SVD, ERG and traps for both WWFit MLE and Slope-MP. Keep every returned column, including failed-fit diagnostics. Use ww_block, ww_role and ww_estimator to identify rows. The temporary one-layer wrapper gives local layer IDs. Trap counts are paired measurements of the same projection. Gram effective rank is exp of the entropy of normalized squared singular values. No eigenvalue arrays, weights or plots are archived.

Checkpoint, split and fit errors are recorded and collection continues. The summary flags incomplete outputs, repeated weight digests, evaluation drift and missing workers. Review ww_error and individual split results during analysis. A failed flag does not discard valid rows. A green workflow means the pipeline executed, not that every measurement succeeded. Invalid plans and infrastructure or storage errors can fail jobs.

## Files and retention

- The collection Actions artifact contains summary.csv, the full Zstandard-compressed metrics.parquet, checkpoint subfolders, plan files, package versions and SHA256SUMS. Retention is requested for 90 days, subject to repository policy.
- Each manual run creates a results/ww-standard-RUNID-ATTEMPT branch under results/RUNID-ATTEMPT in this folder. It contains the summary, plans and artifact checksums. records.jsonl and the full metrics.csv are each included when at most 10 MiB. This is a configurable project budget in archive.py. The checksums describe the original artifact.
- Larger outputs require separate preservation before expiration. No Hugging Face or S3 output is configured.

## Local verification

Use Python 3.12, CPU Torch 2.9.1, requirements.txt and the pinned WeightWatcher checkout on PYTHONPATH as in the workflow. From this folder run

```bash
python -m unittest -v
python campaign.py example matrix
```

The fixture uses synthetic data, checks known perplexity for three splits, runs real WeightWatcher on six projections with both estimators, and simulates a failed checkpoint and a missing worker. For a local collection run each index emitted by the matrix command with python campaign.py NAME worker INDEX in a fresh working directory containing these files, then run python campaign.py NAME summary. Keep out/ separate for each campaign.

Model loading and evaluation adapt the repository's ww_newfamilies implementation at 632eb8630009a45853b32b9cd630e4a9f0208d08.
