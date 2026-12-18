# Crossover re-audit of the December 17 replay

**The cutoff remains the quantity being tested.** The original report matched 866 matrix observations across the three estimators, of which 832 had both ERG gaps for every estimator. The other 34 were I-JEPA projections whose Slope MP trace never crossed zero. Their fitted exponents still belong in the 866-case cutoff comparison.

[Original final audit](https://github.com/CalculatedContent/rg_optimizers/blob/32b90df3a1be2e88dcbd56b9c7cb99f8fab7af6c/experiments/spectral_crossover/final-audit-2026-12-17.md) · [Spectral appendix](https://github.com/CalculatedContent/rg_optimizers/blob/32b90df3a1be2e88dcbd56b9c7cb99f8fab7af6c/experiments/spectral_crossover/appendix-spectral-complete.md) · [Original measurements and fitting code](https://github.com/CalculatedContent/rg_optimizers/blob/2c2455b3178d09864c899ed93db724fd4b8d51bf/experiments/spectral_crossover/precision.py#L78-L139) · [WW 0.9.3 ERG implementation](https://github.com/CalculatedContent/WeightWatcher/blob/a1672e7d831eb473f03b016faa554cee8cbd3a55/weightwatcher/WW_sharp_mp.py#L269-L342)

## Cutoffs and the ERG crossing

The original spectral run attempted all three methods on 1,362 records, including 160 synthetic controls. MLE returned 1,362 fits, Slope MP 1,043 (76.6%) and Silverstein 940 (69.0%). A matched observation requires all three fits to have status ok, finite rank exponent, at least ten **tested** modes and no recorded alpha boundary flag. The historical ten-mode rule counted positive eigenvalues, including numerical nulls. [fits.csv](fits.csv) gives every denominator and cohort. The data contain multiple observations per model or training history.

For descending eigenvalues let T(j) = Σᵢ₌₁ʲ log(λᵢ/g). The signed ERG gap equals the crossing rank minus k, with no leading omission here. The old g is the arithmetic mean of the spectrum, including zeros, and the old crossing falls back to the full rank. The new g = t exp[1/(α−1)] uses the model onset t. WW operates on log scales, drops λ ≤ 10⁻¹² λmax for this diagnostic, sets |T| below 10⁻⁹ to zero, and records the first transition from a nonnegative prefix to a negative one. It leaves the new gap blank without a crossing or valid retained count.

* MLE selects the empirical cutoff by KS. Its fitted Pareto likelihood fixes T(k) near zero, so the usual +1 gap follows algebraically when a lower mode exists.
* Slope MP uses the component onset and posterior count for ERG. The rank test instead starts at the larger of the component onset and upper MP edge.
* Silverstein initializes from Slope MP and refits the population law. ERG uses the population onset and returned k. Rank regression uses the empirical cutoff and measures a sample exponent. Neither this diagnostic nor a small ERG gap identifies the true onset.

| Method | Original medians of absolute gaps, old → new | Counts old / new | Complete-case medians, old → new | Smaller / tied / larger on 832 | Smaller |
|---|---:|---:|---:|---:|---:|
| MLE | 52 → 1 | 866 / 866 | 50 → 1 | 811 / 13 / 8 | 97.5% |
| Slope MP | 52 → 2 | 866 / 832 | 50 → 2 | 817 / 4 / 11 | 98.2% |
| Silverstein | 28 → 12 | 866 / 866 | 25.5 → 11 | 604 / 15 / 213 | 72.6% |

[erg.csv](erg.csv) separates every successful fit, the matched cohort, and the complete cohort. Paired percentages always compare the two scales on the same matrix for the same method. The strictly complete cohort drops 34 of 111 matched JEPA observations (30.6%), which limits comparisons across model families. No other matched group loses matrices. The [no-crossing log](missing_crossings.csv) records ten K and seven Q from JEPA-1k, eight K and nine Q from JEPA-22k. All 34 traces stayed positive through the last resolved mode, with final values from +165.96 to +1,454.17. None exceeded the resolved rank.

Across the 3,345 successful fits, 187 geometric gaps were unavailable. Of these, 76 Slope fits selected zero posterior modes and 16 MLE counts exceeded the resolved rank. Another 84 Slope traces stayed nonnegative, and seven Slope and four Silverstein traces were negative from the first mode. These cases have different causes.

## Other checks on the historical findings

* [Bandwidth sensitivity](sensitivity.csv) measures (maximum rank − minimum rank)/m for the largest absolute log-curvature over bandwidths 0.12, 0.24 and 0.48. The median span was 68.4% for PDF versus 9.4% for the directly smoothed empirical CCDF. The CCDF advantage reversed for SETOL (7.3% PDF, 42.0% CCDF). The direct CCDF median span was 4.8% on square matrices versus 41.9% on rectangular ones. Cohort composition differs. Lower span establishes stability across these smoothers only. The integrated CCDF uses the smoothed density and is a separate column.
* The rank check fits log λᵣ against log(r − ½), slope −β, giving sample α = 1 + 1/β. It holds each tested prefix fixed. Of the 520 matched Slope MP fits below two, 270 (51.9%) reached or exceeded two in this check, 200/358 square and 70/162 rectangular. Silverstein moved by at least 0.5 from its raw initializer on 34/866 fits (3.9%). Median raw initial α was 1.9373 and final population α 1.8794. These are different estimands.
* Muon control K1 at step 547,250 is case `shake-0243`. MLE selected 11 modes and gave α = 9.074, with rank α = 9.301. Slope MP gave α = 1.153, component onset 0.00010524 and posterior count two. Only one mode reached the pure-tail threshold 30.823. The Slope ERG crossing was missing. Default Silverstein refused at an alpha bound. This matrix was ineligible for the matched comparison.
* [Low-entropy recall](localization.csv) pools counts from 842 matched observations with actual weights in that replay. Left/right recall was 31.0%/36.4% for MLE, 54.8%/59.7% for Slope MP and 65.9%/72.5% for Silverstein. Median selected fractions were 34.4%, 27.3% and 47.7%. The comparison uses each method’s own selection. It does not control for rank or measure prediction. The original replay used 4,096 Gaussian vectors per dimension and the fifth percentile of Shannon entropy.
* [Corrected trap runs](traps.csv) found no detections in 640 JEPA or 1,200 Shakespeare permutations. This includes all 128 JEPA matrices, with 99 matched Slope MP estimates below two and 101 matched Silverstein estimates below two. It also covers all 15 failed Slope fits and 12 failed Silverstein fits in JEPA. On Fashion and SETOL, just eight of 6,768 directed comparisons reached squared overlap of at least 0.5 on both sides, none reached 0.9. The comparisons share candidates. Repeated detections give little evidence of a stable individual vector. Zero detections do not prove absence.
* The 16 rank-suppressed MLE results below two all used ten nominal modes, seven resolved. Their cutoffs were near 10⁻³². No Gaussian Slope MP fit tested more than two modes. Silverstein accepted none of the 80 rank-suppressed controls. No control entered the matched cohort.

## Data and reproduction

The original [spectral ZIP](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50200473872/artifacts/17184974868) and [corrected trap ZIP](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50212633612/artifacts/17189578671) have SHA-256 pins in the extraction scripts. The original failed trap calls in the spectral ZIP are ignored. [cases.csv](cases.csv) retains the shard, unique case, original spectrum digest and available checkpoint hashes. The three fit files use these case keys. [cohorts.csv](cohorts.csv) joins the original cases to physical matrix labels, raw signed gaps, curvature spans and trap counts. [Coverage](coverage.csv) gives 668 shared observations with the frozen 1,768-matrix study, [534 additional trained matrices](additional/README.md), and [160 synthetic controls](controls/README.md) kept separate. Of 866 matched observations, 510 were in the frozen study. This re-audit leaves that study unchanged.

Run with Python 3.11+ and NumPy from this directory. The compact inputs are already bundled. The verifier also needs the restored parent atlas.json and extra.json.

```sh
python -B audit.py
OPENBLAS_NUM_THREADS=1 python -B verify.py
```

To refresh the compact inputs first, run `python -B extract.py /path/to/precision-summary.zip` and `python -B traps.py /path/to/crossover-durable-results.zip`. The latter uses the corrected root-level CSVs only. Family and geometry rows overlap. All summary counts use unique case IDs unless reporting mode counts, permutations or directed comparisons explicitly.

The independent verifier checked every successful fit and recomputed [3,153 rank estimates](rank_verification.csv) at the original tested counts, with maximum absolute exponent difference 1.42 × 10⁻¹¹. Of 1,362 spectra, 718 had bitwise-identical archived digests. The other 644 use the same underlying matrices from separately computed spectra, checked against recorded dimensions, identity, resolved rank, stable rank and effective rank. The archived values remain the primary measurements. For JEPA-1k K8 and K14, transferring the archived MLE parameters to the frozen spectrum put T(k) just outside the 10⁻⁹ tolerance and shifted the replayed gap from +1 to zero. Re-estimating α on the original prefix at the fixed threshold changed α by about 5 × 10⁻¹⁴ and restored +1. [roundoff.csv](roundoff.csv) records both results. These two differences concern MLE and are separate from the 34 absent Slope MP crossings.
