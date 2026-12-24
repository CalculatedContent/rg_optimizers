# Pretraining checkpoints and WeightWatcher

[Study inventory](series.csv) · [Pinned inputs](plan.csv) · [GitHub Actions](runs.csv) · [Latest saved results](bundle/README.md)

The latest saved results are a snapshot. While jobs are queued or running, a missing record can mean that its worker has not yet run. Every submitted checkpoint has a pinned Hub commit and either a release tag, a subdirectory or a file path. The individual run manifests also retain superseded attempts. Model weights and validation text stay off GitHub.

## How to read the tables

- Each model ID denotes a training trajectory. Several trajectories can share a study, architecture or training recipe. Counts of trajectories include controls, reproductions and transfer runs. The BabyLM supplemental label covers short experiments that supplement earlier work. It does not represent another long-pretraining family.
- Sampling uses up to eight positive checkpoints per trajectory, including the first and last eligible releases and roughly equally spaced indices in the ordered list of available checkpoints. This is sparse sampling. It can be very nonuniform in training time. The selection rule uses no perplexities. The step unit is in the plan, and the nominal size is approximate.
- The main question concerns change **within** each trajectory. Different tokenizers, languages, context widths, domains and training budgets make raw perplexity across models difficult to interpret. Scores for non-English pretraining are English transfer scores. The coding control is also out of domain. The archive keeps high perplexities, α below two and failed fits.
- Each model uses the same pinned WikiText-2 raw validation text across checkpoints. Concatenate rows with double newlines. Tokenize once for each checkpoint without inserting automatic special tokens. Take 16,384 next-token targets from disjoint windows spaced across the validation split, usually 16 × 1,024, with shorter widths for short-context models. Where specified, reset the first input token per window to the designated start token. Hash both the input windows and the labels. Compute PPL as exp(sum of window negative log likelihoods / 16,384) in natural units with all vocabulary entries. This is a diagnostic sample, not full-set perplexity.
- WeightWatcher 0.9.4 at 8fcfe6d1b358b790921ea4e2d8050686bf1963d6 uses its accurate SVD and separate MLE and Slope-MP fits on each dense block projection. Split packed Q/K/V according to model layout. Include attention output, feed-forward up/down and gate where applicable. Exclude embeddings, vocabulary head, biases and normalization vectors. A failed fit has a missing α. Always check valid counts alongside means.
- The eight alternatives in [scores.py](scores.py) are the arithmetic, geometric and harmonic means, weights proportional to k/M, k, inverse KS, Gram effective rank and the frozen Shakespeare rank-position weights. M is the smaller matrix dimension. Gram effective rank uses normalized squared singular values. The frozen weights transfer by percentile after sorting on effective rank, separately within K, Q, pooled K+Q and all block projections. The Shakespeare fit is exploratory. No weights are fitted to these checkpoints.
- Correlations use five or more comparable, distinct weights with valid means and variable scores. A repeated weight digest counts once per trajectory. Inputs or shape changes quarantine the affected trajectory. Neighboring checkpoints are dependent. The CSVs are intended for inspection before any scientific conclusion.

## Provenance and checks

The jobs run in model order within each discovery batch, with checkpoint workers in parallel. The workflow group queues batches sequentially. The early Dodecahedron snapshot is followed by audited snapshots after the queued batches. The experiment branch holds the results without a merge. Each saved snapshot contains the raw compressed records, an execution environment per worker, model and tokenizer digests, window sums, checkpoint and per-matrix tables, coverage, diagnostics and the hashes of downloaded Actions artifacts.

The Convergent runs are rescored from the same pinned checkpoints. Transformers 4.57.3 reads the older top-level rotary base field. For the two HF5 configurations the intended value is 500,000, whereas the older default is 10,000. The archive puts the first attempts under superseded and excludes them from all summary tables. The audit requires the intended base for these two runs.

The Timaeus log-spaced GPT-2 run uses the [training tokenizer specification](https://github.com/georgeyw/gpt2-fluidstack/blob/a01c5403fc536c520cd6988bdf10143004b8d13b/model_prep/tokenizer.py) for GPT-NeoX. SLIM uses the same author's released tokenizer. MAP-Neo uses the project tokenizer from the 7B repository. DMaS uses the final vocabulary consistently. Each exception is pinned in the plan or its loader. Custom adapters read tensor data with strict shape checks. No downloaded Python files are executed.

To inspect a saved snapshot, run these commands in this directory with Python 3.12. Use a new extraction directory for each snapshot. Omit the partial flag for a strict completion check once all jobs have returned.

```bash
python -m pip install numpy==2.3.5 pandas==2.2.3 scipy==1.17.0
(cd bundle && sha256sum -c SHA256SUMS)
python -m zipfile -e bundle/measurements.zip extracted
python audit.py extracted reconstructed plan.csv --partial
```

The manifest in the branch can include later batches than the latest saved snapshot. The linked run ID and immutable input commit in runs.csv define the exact worker and plan used by each batch.

## Inventory notes

The six batches together cover 483 distinct selections across 61 trajectories and 41 study labels. Of these, 27 trajectories in 20 study groups have evidence of a training run or budget of at least 10B tokens. Of those, 18 trajectories across 11 groups reach the 100B budget category. These bins describe the run or training budget, not the amount of new data in a selected interval. The bins are for filtering. They are not a cutoff for fitting or reporting results.

The [series index](series.csv) links to each public model and notes the source of the token budget. Some projects publish only training steps. Repeated corpora, short studies, supplementary releases, late-only snapshots and reproductions stay visible. The [survey](screen.csv) records candidate repositories, including aliases and cases where metadata could not be resolved. A branch count or number of weight files alone does not establish a trajectory. The four MonoWeb series compare the English–German baseline, mixed, parallel and code-switching conditions. The later batches use full-vocabulary scoring with memory-limited position chunks and temporary FP32 casts for the largest checkpoints.
