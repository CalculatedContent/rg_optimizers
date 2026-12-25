# Broad-text replication

[Results and exceptions](results/STATUS.md) · [Checkpoint means](results/means.csv) · [Per-matrix records](results/records) · [Plan](results/plan.json)

## Selection before measurement

Select conventional causal decoder checkpoints on broad training data before seeing their scores. Use the two smallest Ettin decoders (17M, 32M) in ordinary pretraining, excluding extension and decay. For PolyPythias take seed 1 once per size (14M, 31M, 70M) on The Pile. This is a check on the expected direction in a new set, not an estimate across seeds. [Ettin](https://huggingface.co/jhu-clsp/ettin-decoder-17m) · [PolyPythias](https://huggingface.co/EleutherAI/pythia-14m-seed1)

Use only positive step refs. Sample ten distinct pretraining checkpoints nearest 10%, 20%, …, 100% of the last numbered pretraining step. Exclude initialization. Do not substitute a different model or change the sample based on outcomes. Freeze tags, commits and weight digests before evaluation. No remote code or unrestricted deserialization.

## Test and prediction

Score the same sampled 16,384 next-token targets per run, using 64 disjoint 256-target WikiText-2 raw test windows. Check per-window NLL, target count, loss, PPL, inputs and tokenizer before SVD. Inputs are fixed within each run. Perplexity is a transfer measure and depends on the tokenizer. The primary comparison is within each run.

The primary outcome is Spearman correlation between direct effective-rank-weighted arithmetic mean K+Q alpha and test perplexity. A positive correlation means lower alpha accompanies lower PPL. Report sign and magnitude separately for WWFit MLE and Slope-MP, including any disagreements, reversals and near-zero values. No fitted weights or absolute distances. Treat a run with fewer than five complete points as inconclusive. Time-ordered checkpoints are dependent. These are descriptive comparisons. They do not prove a causal effect of data volume or a universal alpha threshold.

Secondary comparisons use K, Q and all dense block projections, and unweighted arithmetic means. Gram effective rank is exp of entropy of normalized squared singular values. Match valid finite positive fits across estimators, publish denominators, and restrict each correlation to full coverage for that group. Preserve partial estimates, diagnostics and failures. Embeddings, vocabulary heads, norms and biases are excluded. Use WeightWatcher 0.9.4 at the pinned commit and the shared ww_standard scorer and analyzer. Each directory contains a record including scores and a metrics CSV if spectra were measured.

## Execution

The dedicated branch runs one model at a time on a standard CPU runner. The study does not modify the existing coverage queue. The measurement job has read access. A separate publishing job checks archive hashes and saves only generated results to this experiment branch. Repairs must reuse pinned revisions, keep the original raw records and run only affected rows. Do not merge.
