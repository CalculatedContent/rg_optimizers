# Small spectral perturbations at fixed Shakespeare checkpoints

The input comprises every one of the 18 spectra for five seeds at the following checkpoints: SGDM at 20k and 33k, native AdamW at 20k, and modified AdamW at 20k. SGDM 33k and both AdamW 20k checkpoints minimize their optimizer-specific mean perplexity over the original 20k–100k evaluation window. The 20k SGDM snapshots provide a matched-time control. The 33k SGDM spectra come from the previously validated 3,000-update reconstruction. No perturbation changes the performance of the trained model or purports to retrain it.

## Perturb one end of each spectrum

We sort each original eigenvalue array and retain the original WeightWatcher eligibility threshold of 0.00001. The top condition changes the six largest eigenvalues. The bottom condition changes the six smallest fit-eligible eigenvalues. Both use the same perturbations of −1%, −0.5%, −0.1%, +0.1%, +0.5%, or +1%. A separate scale-invariance control multiplies every eigenvalue by 1.01.

For a chosen end, let e be the extreme eigenvalue and b the rank-seven anchor. Set p = 1 + log(1+a)/log(e/b), where a is the signed extreme fractional change. Each affected x becomes b(x/b)^p. Every other value stays fixed. This puts the extreme exactly at (1+a)e and tapers its log displacement to zero at the anchor. The script verifies that all eigenvalues stay ordered and every spectrum keeps its original set of fit-eligible entries. This perturbation tests sensitivity of the fitter to specific small changes in the input spectrum. Real training can move every eigenvalue at once.

## Refit and audit the decisions

We call the official WeightWatcher 0.7.7 CPU implementation with its built-in power-law backend. The helper attempts removals of 2, 3, 4, 5, or 6 upper eigenvalues. It accepts the first removal for which the exponent drops by more than 1 relative to the raw fit. If a candidate instead reaches alpha ≤2 before an accepted drop, it stops and retains the raw fit. Each candidate searches for its own KS-optimal lower cutoff. The package evaluates the acceptance test before the stopping test. We check every baseline exponent, KS distance, tail count and actual removal count against the archived study.

The per-fit output records whether a lower cutoff changes rank on the full spectrum, whether the removal count changes, and whether acceptance turns on or off. Recording ranks avoids mistaking a direct perturbation of the eigenvalue at the original cutoff for a different choice of tail support. For each changed removal count, a second pass uses the official power-law fitter to reconstruct the first divergent iteration, the per-candidate retained counts and the distances to both branch thresholds. A small numerical perturbation can switch the KS cutoff, even when the original exponent lies far from a clipping decision threshold.

Per-seed model averages use the same confidence weighting as the unperturbed study: (k_retained/N)/(D+0.02), with the original full N and the retained support after clipping. Each deterministic scenario applies the same end and amplitude to all 18 matrices of the model. Across scenarios, changes in the five-seed mean show sensitivity to these specified perturbations. They are not sampling uncertainties.

## Sources and replay

The experiment reads the archived curve study's spectra.zip and layer_fits.csv and uses Python, NumPy, pandas and WeightWatcher 0.7.7.

```sh
python perturb_spectra.py --source /path/to/archived_curve_study --workers 3
python summarize_sensitivity.py
```

- [Official clipping helper, WeightWatcher 0.7.7](https://github.com/CalculatedContent/WeightWatcher/blob/bed69101e0b9c50a49970b4a4f9ab9bae3796efd/weightwatcher/RMT_Util.py#L954-L1047)
- [Official KS and exponent estimator](https://github.com/CalculatedContent/WeightWatcher/blob/bed69101e0b9c50a49970b4a4f9ab9bae3796efd/weightwatcher/WW_powerlaw.py#L26-L95)
- [Original Shakespeare clipping study and verification](https://github.com/CalculatedContent/rg_optimizers/tree/f0a39ae2fb4a593968e0d2a97561c155bf94d673/experiments/relative_tail_paper/shakespeare_clip_xmax6)

## Observed sensitivity

| Optimizer / checkpoint | Raw model α range | Strict-six model α range | Acceptance flips at 0.1% | Acceptance flips at 1% |
| --- | --- | --- | ---: | ---: |
| SGDM, 20k | 1.86174–1.86361 | 1.63892–1.63925 | 0/90 | 0/90 |
| SGDM, 33k | 1.96114–1.96842 | 1.67292–1.67419 | 0/90 | 2/90 |
| Native AdamW, 20k | 2.55322–2.55938 | 1.73640–1.74672 | 0/90 | 1/90 |
| Modified AdamW, 20k | 2.51675–2.52311 | 1.97667–1.97749 | 0/90 | 0/90 |

The two 1% SGDM acceptance switches have different causes. At 33k in seed 1341's first-block attention output, the lower cutoff ranks stayed fixed. Increasing the largest eigenvalue by 1% reduced the slope drop at six removals from 1.0598 to 0.9917, moving it across the helper’s criterion. In seed 1342's third-block QKV matrix, the same perturbation switched the raw fitted count from 14 to 99 and the raw exponent from 3.279 to 1.743. The strict exponent still ended below two (1.743 versus 1.779 originally). No lower-end perturbation changed an accepted removal count in any condition.

At the SGDM minimum, 29 of 90 raw fits start below two and contribute 74.69% of the normalized original weight. The strict rule produces 65 values below two, receiving 90.15% of normalized weight. Every strictly below-two baseline remains below two across the 12 shape perturbations for SGDM. Native AdamW includes an isolated exception in seed 1340's third-block attention output: top −0.1% switches the raw tail count from 4 to 10 and changes the accepted removal from two to four. The strict exponent falls from 10.538 to 1.517.

empirical/summary.csv compares the perturbation amplitudes with actual successive 500-step changes in the largest eigenvalue. The median absolute changes span 0.132%–0.183% across the four conditions. Two of 360 such changes exceed 1%. These amplitudes describe typical movements in an individual eigenvalue; the training logs do not establish that neighboring spectra undergo the same perturbation.

The per-fit tables, decision traces, and model averages cover all 5,040 fits. events_by_amplitude.csv counts distinct seed/matrix observations affected by either sign at either end for each amplitude; perturbation_summary.csv reports each individual scenario. The uniform controls preserve all cutoff ranks, removal counts and exponents to numerical precision. The model ranges describe sensitivity to the checked deformations, independent of whether any power law describes the true matrix-generating process.
