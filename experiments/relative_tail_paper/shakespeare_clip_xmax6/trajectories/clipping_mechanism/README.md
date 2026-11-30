# Reconstructing layer exponents on Tiny Shakespeare

ClipXMax can recover a broad power-law fit when two lower cutoffs give nearly the same fit quality. It can also replace a steep upper-tail fit with a different slope measured across most of the spectrum. These two outcomes explain why the choice matters when we average exponents across layers. [Read the illustrated analysis (PDF)](shakespeare_clipxmax.pdf) · [Open the SGDM example (PNG)](illustration/cutoff_switch.png)

## Where the SGDM jump comes from

In seed 1342 the first block’s attention projection had a raw exponent of 1.399, 3.001 and 1.400 at 20,500, 21,000 and 21,500 updates. The fitted tail contained 124, 19 and 124 of the 128 eigenvalues. Between the first two checkpoints, rank-matched eigenvalues moved by a median of 0.186%. Two lower cutoffs exchanged the smallest Kolmogorov–Smirnov distance, D. At 21,000 updates, fitting the broader range on the intact spectrum gave α = 1.400. Removing the top two values and refitting gave 1.412. In this instance, adjacent observations support the broader fit. [Replay, full spectra and fixed-cutoff fits](temporal/README.md)

The same seed provides a counterexample. At 33,000 updates the first block’s MLP expansion had raw α = 4.593 on 17 of 128 eigenvalues, with D = 0.064. Removing three values gave α = 11.489 on eight. Removing four gave α = 1.343 on all 124 remaining values, with D = 0.153. The new interval includes an extensive part of the original spectrum below the raw cutoff. [Illustration](illustration/cutoff_switch.pdf) · [Values for all seven removal counts](illustration/example.csv)

## What happens to the model average

Each checkpoint contains 18 unique matrix spectra. We weight each layer exponent by its fitted fraction k/N divided by D + 0.02, then normalize the weights within each seed. Each table entry gives the mean and standard error across five seeds at the minimum of the mean test perplexity in the 20,000–100,000 update window. Both AdamW minima fall at the first evaluated step in this window. A correction changes each accepted layer’s exponent, retained tail count and D. The 90 paired measurements per row represent 18 layers in five models.

| Optimizer | Updates | Original fits | Refit only if raw α > 6 | Broader fit with support from prior checkpoints | All matrices eligible for refitting |
|---|---:|---:|---:|---:|---:|
| SGDM | 33,000 | 1.967 ± 0.036 | 1.959 ± 0.033 | 1.950 ± 0.033 | 1.673 ± 0.012 |
| AdamW | 20,000 | 2.557 ± 0.102 | 2.394 ± 0.069 | 2.524 ± 0.108 | 1.746 ± 0.025 |
| Modified AdamW | 20,000 | 2.520 ± 0.105 | 2.445 ± 0.077 | 2.497 ± 0.118 | 1.977 ± 0.021 |

Modified AdamW produced raw α > 6 in 55 of 450 matrix observations at the five common checkpoints. SGDM produced 21 of 450 and AdamW produced 60 of 450. These counts support inspecting the two AdamW runs for unusually steep fits. At the modified AdamW minimum, only six of the 36 changed fits started above six. The other thirty help produce the all-eligible mean of 1.977. With the original weights, replacing just the slopes gives 2.138. Updating the weights gives 1.977. [All rules by optimizer](reconstruction_summary.csv) · [Per-seed estimates](reconstruction_per_run.csv) · [Contributions of the fitted layers](averages/README.md)

The high exponents also recur in specific layers. At the five common checkpoints, the first block’s attention output accounted for 20 of 55 high fits under modified AdamW, and the second block’s combined query/key/value matrix accounted for another 17. The 55 fits used a median of 11 eigenvalues. Their median D was 0.102, against 0.099 for the other modified AdamW fits. Under SGDM all 21 high observations came from the first block’s attention output (15) or MLP output (6). Repeated steep slopes on small samples justify examining the cutoff, even when D alone looks ordinary. [Paired fits by layer and checkpoint](averages/layer_pairs.csv)

At the SGDM minimum, 36 fits crossed from α ≥ 2 to α < 2. All started at or below six. Their median fitted fraction expanded from 11.3% to 80.5%. Across all three optima, no newly sub-two case (89 in total) crossed two when we kept the original lower cutoff, either after deleting the top observations or after treating them as censored. On the intact spectrum, evaluating each of those 89 spectra at its proposed broader cutoff already gave α < 2. Small changes to the extreme eigenvalues moved the strict SGDM model average only from 1.6729 to 1.6742. The aggregate changes systematically with the fitting convention even when it is numerically reproducible. [Fixed-cutoff controls](method/README.md) · [Perturbation controls](perturb/METHOD.md)

## A check a user can run on one training trajectory

Inspect k, the lower cutoff and D alongside α. Fit the trimmed candidate’s lower cutoff on the original spectrum with every eigenvalue intact. If the candidate covers a much broader range, check whether its fit quality approaches the raw optimum and whether neighboring checkpoints support the same broad slope and retained count.

The exploratory history rule in the table requires at least three times the raw fitted count and an intact-spectrum D within 0.01 of the best raw D. It also requires at least one of the four preceding 500-update checkpoints to have raw α within 0.25 of the candidate and a fitted count within a factor of 1.25. For passing matrices we use the reconstructed exponent and weights. For every other matrix we use the raw fit. The rule accepts two SGDM matrices, one AdamW matrix and one modified AdamW matrix at their respective minima. These cutoffs illustrate a common single-run check. They still need independent validation. The calculation uses neither test perplexity nor distance to α = 2 to decide which layers to refit. [Reconstruction code](reconstruct.py)

## Controlled spectra

A planted two-slope spectrum shows when a change of fitted range can misidentify the upper-tail exponent. We generated 3,000 gap-free spectra of size 128 with true upper α = 4 and a broader lower regime with α = 1.6. In 218 trials the untrimmed lower cutoff lay inside the true upper regime, but ClipXMax moved it below the breakpoint and returned α < 2. In contrast, none of 30,000 single-slope Pareto controls with true α > 2 newly crossed below two. The controls establish a possible mechanism. A trained matrix has no corresponding known population exponent. [Synthetic methods and results](synth/README.md) · [Separate experiment planting detached modes in the actual spectra](injection/planted_mode_summary.csv)

## Reproduce

Run the commands from this directory in a checkout of the results branch. The parent folder contains the previously published spectra, fit tables and pinned Python environment. The analysis uses the study adapter for WeightWatcher 0.7.7 and caps actual removals at six. The public wrapper handles its cap differently in this version. [Study adapter and version audit](method/README.md) · [Parent data and CPU setup](../README.md)

```sh
python -m pip install -r ../requirements.txt
python ../single_checkpoint/audit_spectra.py --source .. --all-checkpoints --output /tmp/clip_audit.csv
python reconstruct.py /tmp/clip_audit.csv ../single_run/raw_layer_history.csv.gz /tmp/clip_reconstruction
python method/audit_method.py ../spectra.zip /tmp/clip_audit.csv /tmp/clip_fixed_xmin
python averages/crossing_analysis.py --fits ../layer_fits.csv --output /tmp/clip_averages
python perturb/perturb_spectra.py --source .. --output /tmp/clip_perturb --workers 3
python synth/simulate.py --adapter-dir .. --out /tmp/clip_synth
python planted_modes.py --source .. --output /tmp/clip_injection
python temporal/inspect_qkv.py --output /tmp/clip_qkv.csv
```

[Replay the 1,500 CPU updates or inspect the saved spectra offline](temporal/README.md) · [WeightWatcher’s original description of spectral fingers](https://calculatedcontent.com/2023/03/21/weightwatcher-advanced-features-fix_fingers/)
