# Shakespeare Guard correlation flow

The [published Llama Guard 3 1B table](https://weightwatcher.ai/models/Llama-Guard/Llama-Guard-3-1B.html) has 2 of the first 28 and 26 of the last 28 listed matrices below α = 2. The reference file preserves its published α values in ID order. The original estimator and exact base subtraction are unverified. The website's [8B comparison legend](https://weightwatcher.ai/models/Llama-Guard/Llama-Guard-3-8B-img/plot_5.png) identifies a 1B reference, while the [Meta card](https://huggingface.co/meta-llama/Llama-Guard-3-8B) describes a 3.1 8B base. A mislabeled comparison alone cannot show which weights were used to generate the 8B table.

The single-run chart uses the starting Shakespeare checkpoint with the lowest validation perplexity (seed 1340), selected independently of the guard results. In each of four transformer blocks, IDs follow Q, K, V, O, FC1, FC2. We exclude the tied token and position embeddings. Each dot represents one matrix. The chart uses the same vertical scale for both models and extends the pink warning region to cover α below 1.35. The horizontal axes retain the respective matrix IDs. Different architectures and unknown legacy settings limit direct comparisons.

## Verification

All five [audit jobs](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51000508663) succeeded. [The table](tables/flow_audit.csv) pairs each original value with the corresponding rerun. For each method, explicit subtraction and the WeightWatcher base_model argument gave identical α for all 120 final updates. The largest absolute shift relative to the original Slope-MP run was 0.000002813 or less. No threshold crossings changed. We tested the [website helper's clipping option](https://github.com/CalculatedContent/ww_flask_app/blob/4606e12ac3a68cfc6c0ec49f663d1c714e9bef04/utils/ww_helper.py#L813) using the WWFit package under WeightWatcher 0.9.4 as a sensitivity check. It removed zero eigenvalues across 120 fits. All 120 values were below 2 across Slope-MP, MLE, and MLE with clipping.

All 120 Slope-MP values were already below 2 at step 4, with both train and test accuracy at 50%. By step 16, the geometric mean total probability of A or B on training prompts was 99.38%, while test accuracy was 50.16%. This probability is exp(mean conditional binary loss minus mean 65-way loss). In a post hoc check, all 120 fits on W(1024) minus W(16) were also below 2. The early output-format adjustment alone cannot explain the result. The paired time-of-day task had a similar profile. The shared binary objective and small model are plausible contributors. This experiment does not isolate their individual contributions or establish a safety-specific effect.

## Reproduction

Extract the five shakespeare-measured artifacts to results/ and the five shakespeare-audit artifacts to audit/, keeping the seed subdirectories. From this directory run the following commands with numpy, pandas and matplotlib.

```sh
python compare_flow.py
python flow_plot.py reference1B.json figures
```
