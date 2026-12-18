# Should the scoring window follow the proposed tail?

The main comparison lets each candidate nominate its own tail length. The alternative scores every candidate on the same upper 30%, 40% or 50% of each sample. We use the [common reduced grid](../panel.py) for all Silverstein fits, including 1,768 trained matrices and 128 control pairs. The grid has 12,375 Pareto and 925 no-Pareto candidates per spectrum before checking support. The [fixed-bulk Slope-MP experiment](../tail/) uses the same four fixed windows. Neither search rewards proximity to α = 2.

## What changed on the 96 covariance pairs

**Scoring every proposed mode inflated the fitted rank.** True population counts were 6, 29 or 32 of 128. Yet all_k chose k = 127 in 61/96 fits (63.5%) and at least half the spectrum in 70/96 (72.9%). Full AD chose at least half the spectrum in 4/96. None of the four fixed-window variants did so. Above_k produced a similar failure to all_k. Imposing the all_k support requirement on full AD by itself left the control results unchanged.

| Silverstein score | Mean onset error | Median onset error | Mean absolute rank error | Mean absolute α error | Held-out KS |
|---|---:|---:|---:|---:|---:|
| Full AD | 19.00% | 18.55% | 6.91 | 0.607 | 0.02471 |
| Conditional top 30% added | 27.37% | 20.40% | 3.80 | 0.703 | 0.02951 |
| Conditional top 40% added | 40.14% | 18.21% | 2.11 | 0.663 | 0.02561 |
| Conditional top 50% added | 25.99% | 17.89% | 2.31 | 0.623 | 0.02506 |
| Mean top 30%, 40%, 50% added | 38.40% | 18.03% | 2.19 | 0.622 | 0.02504 |
| All k added | 47.93% | 38.94% | 77.53 | 1.229 | 0.03013 |
| Above the k-th added | 45.82% | 38.09% | 74.07 | 1.222 | 0.03076 |
| Six logarithmic windows added | 34.55% | 19.50% | 3.23 | 0.523 | 0.03649 |
| Four logarithmic windows added | 15.67% | 14.74% | 3.05 | 0.492 | 0.03380 |

A fixed window changes the tradeoff. The top 40% gave the lowest rank error in this comparison, yet produced mean onset error over twice that of full AD. Four logarithmic windows reduced mean onset error on this reduced grid but increased mean held-out KS. Larger searches can change these rankings.

**Muon L1 K illustrates why a target exponent is unsafe.** On this reduced grid, each of the three percentage windows and their mean returned α = 2 with just one implied mode. The production solver requires at least two. Both adaptive windows and full AD selected the opposite grid boundary, α = 6.5 with 127 modes. A separate NumPy check of 13,300 shape-scale combinations and eight criteria found no selected-scale discrepancies on this matrix. The maximum score difference was 4.45 × 10⁻¹⁵.

## Cutoff conventions

Let x contain n positive or zero sample eigenvalues sorted from smallest to largest. Let p denote each value's model CDF. For h strict exceedances, condition at x[-h−1]. The conditional CDF equals (p−b)/(1−b) on the top h points, where b is the CDF at that anchor. We require 2 ≤ h < n and 1−b > 10⁻¹². Each window score divides its Anderson–Darling statistic by h. Full AD divides the statistic on all n points by n. The [scorer](windows.cpp) clips only CDF logarithms at 10⁻¹² and 1−10⁻¹².

The Silverstein parameter t is the **population** onset. The model predicts a population fraction f. We convert f to a sample rank proxy k = round(nf), using nearest-even ties. WeightWatcher 0.9.3 [reports x[−k]](https://github.com/CalculatedContent/WeightWatcher/blob/a1672e7d831eb473f03b016faa554cee8cbd3a55/weightwatcher/WW_silverstein.py#L497-L500) as its empirical cutoff. The production fit scores a separate upper-tenth window with conditional KS. The experimental scores below use AD. Their effect on population recovery can be tested directly on covariance controls.

| Rule | Added to full AD | Support |
|---|---|---|
| AD | Nothing | Entire grid |
| AD_matched | Nothing | Exactly the eligible candidates and scales of all_k |
| all_k | Conditional AD on the top k points | 2 ≤ k < n, anchor x[−k−1] |
| above_k | Conditional AD on the top k−1 points | 3 ≤ k ≤ n, anchor x[−k] |
| top30, top40, top50 | One conditional AD | h = round(0.3n), round(0.4n), or round(0.5n) |
| mean345 | Mean of those three conditional scores | All three windows must be supported |
| dyadic, drop2 | [Six or four nested conditional windows](../) | Previously scored on the same grid |

The two adaptive rules answer different questions. The first includes the k-th observed mode in the scored data. The second conditions on it, excluding that observation from scoring. In both cases, candidates with different fractions can win by changing the scoring set. AD per observation also tends to be noisier at small h. The matched full-AD baseline separates the effect of restricting candidate support from the effect of adding the conditional loss. We omit null-model wins under adaptive scores because pure MP lacks a proposed tail size. Where fixed-window alternatives lack numerical support we omit that comparison. Raw wins apply no complexity correction.

The fixed-bulk Slope-MP study uses the [previous native fits](../tail/out/) stored to 12 significant digits. It varies the Pareto onset, exponent and fraction independently at fixed MP bulk mean and effective aspect ratio. The candidate count can reach 2,184, including the native solution. The contiguous posterior prefix defines the rank. A sample-mixture onset and a population covariance onset estimate different quantities. Use the 96 additive controls for direct Slope-MP onset recovery and the 96 covariance Pareto controls for Silverstein. Training spectra can reveal sensitivity only.

## Tables and reproducibility

* [Silverstein recovery](out/silver_recovery.csv), [paired differences](out/silver_paired.csv), [real matrices](out/silver_real.csv), [no-Pareto controls](out/null.csv) and [all simulated predictions](out/silver_controls.csv.gz).
* [Slope-MP recovery](out/slope_recovery.csv), [paired differences](out/slope_paired.csv), [real matrices](out/slope_real.csv) and [all simulated predictions](out/slope_controls.csv.gz).
* Individual gzip CSVs under [out/](out/) preserve the selected shape and scores by matrix. Population count k before rounding and integer rank are separate fields in the Silverstein tables. The fields xmin and anchor distinguish the k-th largest observation from the actual conditioning point. The full AD and mean345 rows lack a single conditioning point. Tiny matrices have separate summaries. No Slope-MP fit is available below 12 numerically positive modes.
* The matched 95% intervals resample 10,000 whole train/test pairs within each design and suite. A cutoff hit means ≤ 25% absolute relative error. A simultaneous hit also requires |Δα| ≤ 0.25 and |Δrank| ≤ 4. The labels mid and rnd denote midpoint and randomly sampled Pareto populations. Both pools these 96 covariance pairs. Add denotes the 96 sample-mixture pairs.

Run from grid/ after preparing the spectrum manifests, native Slope-MP files and common grid baselines. Use the pinned minimal WeightWatcher package and Python dependencies in [the tail experiment](../tail/). The search creates any missing dimensionless CDF banks with the original solver. The verification pass needs the saved 1.0.npz work file.

```bash
export PYTHONPATH="$PWD:$PWD/minimal:$PWD/dyadic" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python dyadic/coverage/search_windows.py 2
python dyadic/coverage/report_windows.py
python dyadic/coverage/verify.py
python dyadic/coverage/slope_windows.py 2
```
