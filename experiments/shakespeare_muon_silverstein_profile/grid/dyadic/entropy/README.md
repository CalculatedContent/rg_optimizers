# Can a low-entropy prefix identify the cutoff?

**Entropy can corroborate a change in the singular vectors. It cannot establish a Pareto tail.** A paired rotation test changed the detection rate on 96 known Pareto controls from 79.2% to 3.1% while preserving every eigenvalue. All 16 two-atom controls had a detected change, although none has a Pareto distribution. These controls separate localization in a chosen basis from tail identification.

## A check independent of the fitted exponent

We use [verified vectors](../vectors/load.py) in descending singular-value order. Among 1,208 archived matrices with both sides, 131 ten-mode classifiers lack enough information for this scan. The remaining 1,077 include 364 K/Q matrices. This snapshot covers 282 AdamW, 250 Muon and 232 SGDM Shakespeare matrices, 43 Modern-29M, 252 Fashion, 10 SETOL and eight VGG matrices. No JEPA vectors entered these counts. The 1,768-spectrum campaign has wider coverage. The script uses any additional complete pairs in a refreshed vector archive.

1. For each side and each mode let p denote squared normalized vector coordinates. Use H = −Σ p log p / log d for ambient dimension d. Rank −H across modes separately on U and V, center each rank series, and set its population standard deviation to one. Sum the two series with equal weight and standardize again to obtain z. Higher z indicates relatively low entropy. These singular vectors are the respective eigenvectors of WWᵀ and WᵀW.
2. Search all cuts k leaving at least five modes on each side. Maximize the one-sided statistic T(k) = Σᵢ₌₁ᵏ zᵢ / √[k(n−k)/(n−1)]. For all n cyclic shifts of the paired series, recompute the maximum over k. The fraction at least as large as the unshifted maximum, including ties and the original arrangement, is the scan reference. At a prespecified candidate rank, compare only that rank across shifts. The comparison keeps each vector pair intact and preserves local dependence up to wraparound. Cyclic invariance is a working reference. Trends in rank can violate it, and a maximum can mark a smooth gradient.
3. Mark a **change** if the scan reference is ≤ 5%, at least one side has ≥ 10% low-entropy modes in the prefix using the dimension-specific [5th percentile Haar thresholds](../vectors/reference.json), and average entropy rises across adjacent equal windows of up to eight modes on each side of k. A matrix with at least 10% low-H modes overall on either side but no accepted change is **diffuse or unresolved**. The remainder are **weak**. These exploratory thresholds and unsigned proximity checks carry no multiple-testing guarantee. U and V share a matrix. Cross-side checks describe agreement.
4. Compare native MLE inclusive counts, Slope-MP contiguous posterior counts, and the rounded population mass times dimension from the common reduced Silverstein grid. These are candidate truncation ranks with distinct interpretations. Only ranks leaving ≥ 5 modes on both sides enter the comparison. Require a change, a candidate within a factor √2 of the change point, and a fixed-rank reference ≤ 5% with ≥ 10% low-H prefix enrichment on at least one side. This is a **supported rank**, independent of α. Participation ratio and WW localization are recorded separately as top/rest ratios. They share the underlying vectors with entropy.
5. The exploratory guided rule chooses the nearest supported Silverstein rank in absolute log₂ distance. Ties prefer full AD, then four windows, then six. If none qualifies, retain full AD and flag missing support. This is a sensitivity test over candidate fits, including grid-edge fits, not a validity filter for Pareto structure.

## What the real matrices show

The [paired scan](out/summary.csv) found 524 changes (48.7%), 354 diffuse or unresolved cases and 199 weak cases. Among K/Q, 120 of 364 (33.0%) had changes. Only 35 K/Q matrices supported one of the three Silverstein ranks. The U-only scan crossed its 5% threshold in 129 K/Q matrices. Just 17 also crossed the fixed-rank threshold on V at the selected U rank. For **Muon L1 K**, the combined reference fraction was 1.000, U was 0.992 and V was 0.875. This analysis gives no support for resolving that exponent.

The [matched-rank control](out/rank_null.csv) compares the candidate with its own matrix's detected change and with every other eligible change in its family, mode count and K/Q versus other stratum. Groups need ≥ 4 cases. This isolates the effect of generic rank preferences. A match here requires only distance within √2. Eligibility varies by method.

| Candidate | Cases | Own change | Other matched changes | Difference |
|---|---:|---:|---:|---:|
| Native MLE | 505 | 11.3% | 19.5% | −8.2 pp |
| Native Slope-MP | 493 | 53.8% | 37.1% | +16.7 pp |
| Silverstein full AD | 474 | 16.9% | 19.1% | −2.3 pp |
| Silverstein four windows | 491 | 35.6% | 26.5% | +9.1 pp |
| Silverstein six windows | 494 | 43.9% | 27.6% | +16.3 pp |
| Fixed quarter | 523 | 43.2% | 43.2% | 0.0 pp |

The [same-matrix comparison](out/agreement.csv) further restricts to 839 matrices where all eight cuts are eligible. Of the 438 with a change, 168 supported Slope-MP, 157 six windows, 118 four windows, 52 full AD and 34 MLE. A fixed quarter alone reached 161. This explains why raw alignment can overstate the specificity of a fitted cutoff.

## Controls and prediction

The 128 training matrices use the same seeds and generation sequence as the main covariance experiment. Each has two variants with the same ordered singular values. One keeps U and replaces V by independent Haar vectors. A positive control for k > 0 gives both sides separate Haar blocks on the first k and last n−k coordinates. This plants a basis-dependent change at a known rank. The scan detected 112/112 planted changes, 0/16 original MP nulls and 16/16 original two-atom controls.

On the common **reduced** Silverstein grid, only 3 of 96 Pareto fits switched away from full AD under the guided rule. Mean absolute onset error fell from 19.00% to 17.95%. The paired difference was −1.05 percentage points [−2.92, 0.00]. Rank error fell from 6.91 to 4.59 modes and α error from 0.607 to 0.571. Mean held-out KS moved from 0.02471 to 0.02492. The [paired intervals](out/paired.csv) resample training/test pairs within six designs 10,000 times. With only three switches, this provides little evidence to adopt an automatic replacement. The control results differ from the dense Silverstein grid because the candidate sets differ.

Run from the grid directory after restoring vector chunks, both native [tail](../tail/) results, the three common-grid real tables and screen_controls.csv.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python dyadic/entropy/study.py
python dyadic/entropy/validate.py
```

The [main table](out/changes.csv.gz) preserves each scan and selection. Each method has a separate annotated rank file. [Controls](out/controls.csv.gz) and [recovery summaries](out/recovery.csv) retain the decisions with their generative truths. The validation script checks the cumulative-sum implementation against direct rotations, checks the matched left sides, and computes rank controls and paired intervals.
