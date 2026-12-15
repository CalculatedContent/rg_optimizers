# Thamm bootstrap on archived spectra

[Primary run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/49463079952) • [High-LR MNIST supplement](https://github.com/CalculatedContent/rg_optimizers/actions/runs/49463214045)

The 852 IDs cover 12 pretrained VGG matrices, 360 Fashion-MNIST matrices at the best saved test accuracy, 90 SETOL MNIST matrices, and 390 Shakespeare matrices at minimum saved validation perplexity. AdamW and SGDM each have five seeds. Muon has five configurations with the same seed. For SETOL the primary workflow updates the starting manifest with exact replays. A saved final state below peak is included only in the audit files. The supplement retries the remaining high learning rates and tests verified recoveries.

Each spectrum gets 360 paired draws under the historical MLE null, with empirical bulk resampling and a new Pareto tail. All eligible estimators reselect their tails and refit on each draw. These p-values describe calibration under that shared generator. They cannot establish which fitted population model generated the data. The common KS column puts all three fits on the same conditional KS convention. The native MLE statistic retains the historical xmax convention. Silverstein uses the fitted population exponent and maps the fitted population fraction to the top k empirical eigenvalues. Its KS measures only that tail. Tail energy is the fraction of total squared singular values above the selected cutoff. Log-log RMSE uses natural log survival at midranks.

All 150 ten-mode classifier outputs are below the size requirements for Slope MP and Silverstein. Inspect unavailable counts, short tails, boundary fits and refit failures alongside matched comparisons. Missing refits contribute worst-case p-value bounds. The same-model layers are dependent.

## Rebuild the joint table

Run in this directory using Python 3.12, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and matplotlib 3.10.8 after both workflows complete.

```sh
gh run download 49463079952 -n real-thamm-report -D primary
gh run download 49463214045 -n extra-peak-tests -D extra
python combine.py primary/matrix_results.csv extra/report/matrix_results.csv combined
```

The script replaces only final-only rows with verified peak rows. The combined summary excludes any remaining final-only rows. Each shard artifact contains the selected checkpoint metadata and compressed refit logs with sample hashes. The primary peak-spectra artifact records the manifest and dense spectra actually used.
