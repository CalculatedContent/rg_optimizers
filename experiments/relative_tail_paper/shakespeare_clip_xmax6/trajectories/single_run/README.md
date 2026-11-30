# Checking finger clipping from one training run

Repeated checkpoints can show whether a layer returns to a broader spectral tail on its own. A second training seed is unnecessary for this check. We screened each Shakespeare run separately, then counted how often the same rule flagged runs of each optimizer.

## When to inspect a run

At each recorded training step, count how many distinct weight matrices have raw α > 6. Flag the run for a clipping comparison if **at least two matrices exceed 6 at more than half the checkpoints** in a declared training window. This is an exploratory screening rule for the 18-matrix Shakespeare GPT. A flag calls for inspecting layer fits. A large exponent alone can describe a stable, steep tail.

| Window used for the decision | SGDM runs flagged | AdamW runs flagged | Modified AdamW runs flagged |
|---|---:|---:|---:|
| All 161 recorded checkpoints from 20k to 100k | 0/5 | 3/5 | 5/5 |
| First 81 checkpoints of that window, 20k to 60k | 0/5 | 2/5 | 3/5 |
| Five saved checkpoints at 20k intervals, 20k to 100k | 0/5 | 3/5 | 3/5 |
| From initialization through the optimizer's minimum mean test perplexity in the 20k–100k window | 0/5 | 2/5 | 1/5 |

We chose this screen after inspecting these runs. The dense full-window comparison uses future information relative to the perplexity minima. The minima occur at 33k updates for SGDM and 20k for both AdamW variants. The labels depend on the window, sampling frequency and number of matrices. The [per-run results](run_results.csv) give all counts.

## Which layer warrants a second fit?

Compare the raw and clipped estimates at the checkpoint of interest using the [single-checkpoint procedure](../single_checkpoint/README.md). Then find nearby raw fits for the same layer **within that run**. If the proposed broader exponent and tail count recur naturally, report the raw short-tail fit and the temporally supported broader fit. A stable steep tail that persists through neighboring checkpoints supplies little temporal reason to clip. Training can also cause a genuine change of regime, so smoothness alone does not establish a correct exponent.

For a concrete example, take the positional embedding of modified AdamW run 1344. At 19k its raw fit used 49 eigenvalues and returned α = 1.391. At 19.5k and 20k the raw fit selected eight eigenvalues and returned α = 3.616 and 3.590. Clipping the 20k spectrum returned α = 1.413 on 46 eigenvalues. The untrimmed fits at 20.5k and 21k returned α = 1.388 and 1.387 on 49 eigenvalues. The earlier 19k checkpoint was already available at 20k. The later observations strengthen the case retrospectively.

The same layer in SGDM run 1344 gave raw α between 1.342 and 1.430 at every checkpoint from 20k to 100k, on 35–54 eigenvalues. Other SGDM layers can switch tails. In SGDM run 1342, the first block's QKV projection returned α near 1.40 at 20.5k and 21.5k on 124 eigenvalues and α near 3.00 at 21k on 19. The whole-run screen and the layer check answer different questions.

## Run on your own data

Give the screener a CSV with step, layer and raw alpha; use one row per matrix and checkpoint. The seed and optimizer arguments below select only a single run from the included table. For a separate single-run file, those arguments are optional.

```sh
python run_screen.py raw_layer_history.csv.gz --arm modified --seed 1344 --start 20000 --end 100000 --stride 500
```

The next command checks earlier raw fits of the same layer for agreement with the clipped estimate. The example uses an absolute exponent difference of at most 0.25 and a tail count within a factor of 1.25. The output shows each observation, so the user can judge how often the broader fit recurs. Add `--look-ahead` for a retrospective comparison with later checkpoints. This second command and the benchmark use pandas.

```sh
python layer_history.py raw_layer_history.csv.gz --arm modified --seed 1344 --layer transformer.wpe.weight --step 20000 --candidate-alpha 1.4126 --candidate-k 46 --window 2000
```

[CSV formats and screener options](CLI.md). To rebuild the screening table from the supplied data, run `python benchmark.py`.

## Data

The [raw fit history](raw_layer_history.csv.gz) contains 54,270 recorded fits from 15 runs, 18 matrices and 201 checkpoints from initialization to 100k. The table aligns column names across the original logs. The 20k boundary occurs once per run. We verified the ten original AdamW parent histories against their long-run continuations at 20k. Refitting changes the reported spectral diagnostic; it does not modify the stored weights or their perplexity.

[SGDM data](https://github.com/CalculatedContent/rg_optimizers/tree/c9c527a272440658eda89c83e15ac9747f9bbc24/short_test_adamw_graft/experiments/2026-11-28_sgdm_100k) · [Original AdamW data](https://github.com/CalculatedContent/rg_optimizers/tree/163980048ab7381e02b97a8620b25ddefa52b613/short_test_adamw_graft/experiments/2026-11-24_adamw_replay) · [Original modified AdamW data](https://github.com/CalculatedContent/rg_optimizers/tree/e0440e5a42dc6ba7f19d2d170f1a0d7551a16410/short_test_adamw_graft/experiments/2026-11-24_five_seeds) · [Both AdamW continuations](https://github.com/CalculatedContent/rg_optimizers/tree/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-30_adamw_long100k/results)
