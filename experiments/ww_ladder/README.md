# WeightWatcher checkpoint ladders

[Open the paired sweep](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51387379404) · [Pinned checkpoint inventory](ladder/checkpoints.json) · [Workflow](../../.github/workflows/ww-ladder.yml)

The experiment measures the released DataDecide FineWeb-Pro and standard Pythia trajectories. It includes every named step in the ten selected repositories at the December 23, 2026 snapshot. The models are already trained. No spectral criterion selects checkpoints. Validation loss can be used for selection while test loss stays separate.

| Family | Model label | Width | Blocks | Revisions | Stored matrices per checkpoint | Split projections per checkpoint |
|---|---:|---:|---:|---:|---:|---:|
| DataDecide | 10M | 144 | 8 | 42 | 34 | 40 |
| DataDecide | 20M | 192 | 16 | 39 | 66 | 80 |
| DataDecide | 60M | 384 | 16 | 75 | 66 | 80 |
| DataDecide | 90M | 528 | 16 | 75 | 66 | 80 |
| DataDecide | 150M | 768 | 12 | 234 | 50 | 60 |
| Pythia | 14M | 128 | 6 | 154 | 26 | 18 |
| Pythia | 31M | 256 | 6 | 154 | 26 | 18 |
| Pythia | 70M | 512 | 6 | 154 | 26 | 18 |
| Pythia | 160M | 768 | 12 | 154 | 50 | 36 |
| Pythia | 410M | 1,024 | 24 | 154 | 98 | 72 |

The target is 1,235 checkpoint revisions, 60,406 stored matrices, 55,788 additional projections, 232,388 estimator rows and 4,940 evaluation measurements. The plan contains 225 disjoint analysis jobs. Each Hugging Face repository is pinned by SHA. A main alias is collapsed only with matching weight evidence. The numerical model labels are the publishers' identifiers. Use the actual parameter counts in checkpoints.csv when comparing sizes.

DataDecide includes default, small-aux-2 and small-aux-3. The 150M small-aux-2 repository has steps through 210375 while the default ends at 38157. Keep its additional steps separate. Pythia uses the five standard repositories. Separately named seed replicas, older v0 runs and deduplicated variants are outside this inventory. Compare across steps within a seed first. A published endpoint carries no guarantee of optimality.

## Spectra and diagnostics

The source is [WeightWatcher 0.9.4](https://github.com/CalculatedContent/WeightWatcher/tree/8fcfe6d1b358b790921ea4e2d8050686bf1963d6) pinned to the development commit. Each matrix is measured twice with the same randomization seed, using pl_package=ww for WWFit/MLE and pl_package=sharp_mp for Slope-MP. The seed is a stable function of the repository and matrix name so shuffles also match across steps. All 2-D tensors, including embeddings and the output head, are in scope. The per-checkpoint tensor inventory also records excluded lower-dimensional tensors.

Within a transformer block, keep the full attention QKV projection and split Q, K and V. GPT-NeoX packs them per head. OLMo packs them in contiguous groups. Also keep the full OLMo feed-forward projection and split it into up and gate. Aggregate correlation traps once per stored tensor. Report derived projections as a separate view to avoid counting the same weights twice. Each count is conditional on its recorded shuffle.

The native WW calls enable vectors, randomize, traps, ERG, detX and mp_fit. Each uses accurate SVD on CPU and no top clipping. Identical KDE evaluations within one matrix are memoized. Set WW_MEMO_KDE=0 to disable this optimization. Unit tests check parity with ordinary WW calls. The native layer name is a placeholder for an isolated matrix, and the original tensor key is in matrix and source_matrix.

- Use analysis_complete for capture coverage, fit_ok for alpha and erg_ok for the ERG gap. A missing tail or crossing can occur in a fully executed analysis. Keep native failure sentinels for audit and exclude them from numerical means.
- In modes.csv.gz, mode 0 is the largest singular value. U and V correspond to the stored matrix orientation. WW reports histogram entropy in nats. Fields ending in _norm divide by log(100). Both sides include localization and participation ratios.
- The *_region columns use each fit's xmin. The *_selected flags identify the actual fitted set, including the Slope-MP posterior mask. The two selections can differ. Per-side tail summaries and percentiles are retained. Vector directions are not matched across runs.
- spectra.npz contains observed and randomized spectra, the randomized reference, detected trap eigenvalues and available MLE fit arrays. Read it with allow_pickle=False. diagnostics.json retains the native summaries, configuration and joint solver outputs.

## Perplexity

Each measurement scores 16 disjoint windows of 1,024 next-token targets for 16,384 targets per probe. All windows use causal context with no padding. FP32 logits include the full stored output vocabulary. The reported perplexity is exp(total cross entropy in nats divided by target count). Counts and sums allow recomputation. Probe manifests include source paths, revisions, file digests, offsets and token-array digests.

- training_corpus samples the original [AI2 FineWeb-Pro token files](https://huggingface.co/datasets/allenai/DataDecide-data-recipes) or [Pythia Pile token files](https://huggingface.co/datasets/EleutherAI/pythia_pile_idxmaps). Windows span the first 65,536 IDs of the first shard. This measures the training distribution. Exposure to these exact examples at a given step is unknown.
- wikitext_train, wikitext_validation and wikitext_test use fixed samples from [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext) with each family's tokenizer. These external measurements are separate from the authors' logs. The test sample is reserved for reporting. No claim is made that web pretraining excluded all Wikipedia text.
- Run `python -m ladder.published datadecide-validation.csv` to attach [AI2's published validation table](https://huggingface.co/datasets/allenai/DataDecide-ppl-results) to the snapshot. It contains 11 validation sets for 301 of 465 matching model, seed and step triples. Missing matches stay blank. The 150M auxiliary extension is particularly sparse in the published table.

## Original loss histories

The published/ folder contains two independent tables. Join by uid and verify the revision SHA. Neither table uses interpolation.

- [DataDecide validation](published/DataDecide_validation.csv) covers 301 matched steps and leaves the other 164 blank. AI2's public dataset uses the filename train for a table of validation measurements.
- [Pythia run history](published/pythia-history.csv) contains 414 exact-step training loss values, four validation results and three test results. The matches use the public [EleutherAI project](https://wandb.ai/eleutherai/pythia), including the v2 run configuration, standard data path, batch, precision, horizon, seed 1234, width, depth, learning rate and step. Training perplexity is exp(logged training loss). Matching is by run metadata. The public run history does not establish a cryptographic link to the weights. The 70M and 160M histories have 153 matches each. The 410M history has 108 after its restart. These records exclude unmatched 14M and 31M runs. Regenerate with `python -m ladder.pythia_history pythia-history.csv`.

## Outputs and replay

The workflow saves raw-<shard> and rows-<shard> artifacts with 90-day retention. Each raw tarball is keyed by model and revision. Each numbered matrix folder has its own matrix.json with source key, projection, block and shape. The tables can be joined on uid and matrix_id. The final ladder-summary artifact contains all-metrics.csv.gz, checkpoints.csv, checkpoint-summary.csv, invalid-estimates.csv, gaps.csv, summary.json and replay.json. Treat an incomplete audit as a coverage report. Download raw archives before artifact expiry for longer retention.

To reproduce a job from experiments/ww_ladder with Python 3.12, place the pinned WeightWatcher source checkout on PYTHONPATH and export WW_REF from the workflow. Use the single-thread BLAS settings in that file. Use a new output directory per replay.

```bash
bash install.sh
python -m unittest discover -s ladder -p 'test_*.py' -v
python -m ladder.plan
python -m ladder.run datadecide-10m-final --dest out
python -m ladder.run pythia-14m-final --dest out
```

Unpack the rows artifacts into tables/<shard> and run `python -m ladder.merge plan.json tables merged`. The audit checks exact checkpoint identifiers, both estimators per expected matrix, every block and role, matching trap counts, and the perplexity totals. A missing shard, partial record or duplicate fails the audit. For a targeted replay, put a nonempty JSON array of failed shard names in experiments/ww_ladder/replay.json on the experiment branch. A replay subset has its own audit. Combine the successful tables with replacements and recheck against the full original plan before declaring completion.

## Independent check of the raw archives

The helper in [audit_raw.py](ladder/audit_raw.py) reads the unmodified pairs of ZIP files from GitHub Actions. For example, place raw-datadecide-10m-000.zip and rows-datadecide-10m-000.zip in a directory named downloads. Run the command below from the experiment folder. Use a fresh destination each time. To check more shards, append their names to the same command.

```bash
python -m ladder.audit_raw downloads checked datadecide-10m-000
```

This verifies the pinned inventory, archive digests, matrix counts, mode counts, equality between sorted eigenvalues and mode records, randomized trap eigenvalues, fitted-set sizes and U/V entropy means. It then runs the same table audit used by the workflow. Read checked/mode-audit.json for mode coverage and checked/merged/summary.json for the subset size, fit counts, ERG availability and gaps.
