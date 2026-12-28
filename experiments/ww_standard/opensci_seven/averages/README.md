# Whole-model α across eight Open-Sci 130M training runs

The comparison covers 284 distinct sets of weights. All use the same 16,384 WikiText-2 test targets. Each checkpoint has 22 blocks with seven matrices apiece plus one tied token matrix. WeightWatcher 0.9.5 returned 44,020 successful MLE fits and 40,992 successful Slope-MP fits. The means use all successful fits, including large exponents. No missing fit was imputed.

[Method comparison](tables/methods_summary.csv) · [Final model averages](tables/final_releases.csv) · [Single-matrix sensitivity](tables/deletion_summary.csv) · [Change decomposition](tables/decomposition.csv) · [Inputs](../results/provenance.json)

## What changed with the average?

Each entry below is a median across eight within-run Spearman correlations of α with test perplexity. A positive sign means lower α accompanies lower perplexity. These comparisons are exploratory, with no independent set of training runs for method selection.

| Matrix average | Slope-MP | MLE |
| --- | ---: | ---: |
| Arithmetic | −0.514 | −0.647 |
| Gram effective rank | −0.608 | −0.693 |
| Geometric | −0.346 | −0.712 |
| Arithmetic weighted by k/N | +0.485 | +0.265 |
| Geometric weighted by k/N | +0.501 | +0.456 |
| Shifted harmonic weighted by k/N | +0.603 | +0.566 |
| Shifted harmonic weighted by k | +0.610 | +0.575 |

For the k-weighted shifted harmonic mean, all eight correlations were positive with both estimators. This held after dropping any single matrix. Excluding all query matrices lowered median ρ to +0.206 and +0.331. Excluding all keys raised it to +0.663 and +0.626, respectively. These are changes in the statistic. The underlying model was never modified.

**Coverage matters.** Holding matrix identity fixed within each trajectory gave +0.173 and +0.389 on the subset of 75–94 matrices per dataset with valid Slope-MP fits throughout. Using the 23 shared saves and a fixed set throughout those saves gave +0.472 and +0.485, positive for all eight runs. Across final releases the k-weighted shifted harmonic mean gave ρ of −0.071 and −0.381. Training progress and comparisons between datasets are different questions.

## Methods

Each matrix contributes one exponent from each estimator when its fit succeeds. The variable k is the measured num_pl_spikes field. For Slope-MP it equals the posterior tail count. MLE uses its own fitted tail count. The original [tail-confidence convention](https://github.com/CalculatedContent/rg_optimizers/blob/dae47a7195674c215925004ba23e2fc6ec4e3f5e/README.md) uses k/N with N the larger matrix dimension. N is 512 for attention, 2,256 for MLP and 50,304 for the token matrix. All have 512 Gram eigenvalues. This convention gives more relative weight to square attention matrices than a weight of k alone.

After normalizing the selected weights w to sum to one, A is the weighted sum of α, G is exp of the weighted sum of log α, H is the reciprocal of the weighted sum of 1/α, and S is one plus the reciprocal of the weighted sum of 1/(α−1). M denotes the ordinary median. The pooled row uses S with weights proportional to k. This is motivated by the common-exponent continuous Pareto likelihood with fixed cutoffs. It is an aggregate of fitted exponents for Slope-MP. No joint Slope-MP model was fitted.

Gram effective rank uses entropy of normalized squared singular values. The two precision weights use MLE's reported σ = (α−1)/√k. Slope-MP has no such σ. Adjusted confidence multiplies k/N by 1−D using fit distance D. This is a heuristic. All weights are functions of the matrices or their fits.

The training comparison omits the first numbered checkpoint per dataset and treats the release separately. Seven runs contribute 35 numbered checkpoints each from 4k to 72k. CommonCorpus contributes 23 from 28k to 72k. The shared comparison uses the same 23 steps in all runs. The late interval is 60k–72k, with seven saves per run. The separate main release is assigned publisher step 72,661. Successive saves are dependent. The data contain one run for each training set.

The within.csv output also reports correlations between first differences in α and log perplexity. The change decomposition uses the common successful fits at each pair of endpoints, then averages the two orders of changing exponents and weights. The composition term is the residual from changing the set of matrices. The drop-one analysis gives failed fits zero weight. Filtering Slope-MP values near 6.5 is a separate sensitivity test only.

## Reproduction

Use Python 3.12 and the package versions in requirements.txt. Run from this directory. The optional OpenSci_130M_matrix_inputs.zip accompanying the report supplies the already verified data/matrices.parquet. The Parquet SHA-256 for this export is d2974153055e0167fadc1bb69b327089713f4d51e521d9f6bb28181724bf64ec.

To rebuild that input from scratch, place the 14 [seven-run artifacts](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52228680904) and the [original C4 artifact](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52224750812) listed in the [receipts](../results/provenance.json) under a local archives folder. Name each github-actions-artifact-ID.zip or use shard0.zip through shard13.zip plus shardc4.zip. Run the optional recovery command below. The script checks archive and file hashes, model pins, targets, losses recomputed from the 64 window NLL sums, and the corresponding saved per-matrix rows. The archived records are also on Hugging Face for [seven datasets](https://huggingface.co/datasets/charlesmartin14/weightwatcher-pretraining-ladders/tree/e1a8b00b61f155c5d83a669bfbf989c392dc624a/ww_standard/opensci_130m_seven/52228680904-1/collection) and [C4](https://huggingface.co/datasets/charlesmartin14/weightwatcher-pretraining-ladders/tree/aa08f517cd5528948753338a3b62b15dc22173d5/ww_standard/opensci_c4_130m/52224750812-1/collection).

    python -m pip install -r requirements.txt
    # Optional when using the derived matrix inputs
    python recover.py archives ../results
    python methods.py
    python controls.py
    python report_means.py

The tables directory will contain the full comparisons, ablations and per-checkpoint estimates. The output directory will contain the PDF, two plots and a wide CSV. No model inference or training is needed for the analysis.
