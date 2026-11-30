# Individual Shakespeare layer exponents

Each panel follows one matrix in one training run. Every point is its raw, unclipped WeightWatcher α at a recorded checkpoint. The 201 observations run from initialization to 100,000 updates at intervals of 500. The vertical scale for each matrix matches across seeds and optimizers. The horizontal reference marks α = 2.

| Optimizer | Run 1344, all 18 matrices | All five runs, one curve per panel |
|---|---|---|
| SGDM | [View the plots](shakespeare_sgdm_seed1344.png) | [Open the PDF](shakespeare_sgdm_single_runs.pdf) |
| Modified AdamW | [View the plots](shakespeare_modified_seed1344.png) | [Open the PDF](shakespeare_modified_single_runs.pdf) |

In both PDFs, pages 1–3 cover run 1344, pages 4–6 cover 1340, pages 7–9 cover 1341, pages 10–12 cover 1342 and pages 13–15 cover 1343. Each page follows six matrices. The CSV contains [every recorded α for run 1344](individual_alphas_seed1344.csv). Each row identifies the optimizer and training step. Each remaining matrix column gives its exponent. For other seeds, consult the [full raw history](../../single_run/raw_layer_history.csv.gz).

## Reproduce

From this directory in a checkout, install the parent study's numerical requirements and pypdf. Run the two scripts below. To export the numeric values for a different seed, add `--seed` and its identifier to the export command.

```sh
python -m pip install -r ../../requirements.txt pypdf
python plot_single_runs.py --input ../../single_run/raw_layer_history.csv.gz --output .
python export_values.py ../../single_run/raw_layer_history.csv.gz individual_alphas_seed1344.csv
```
