# WeightWatcher checkpoint coverage

Snapshot 2026-12-26 02:24 PST. Each checkpoint is counted once by repository, commit and step or epoch.

**1,969 of 6,639** entries have a verified test perplexity and matching MLE and Slope-MP rows. 22 have matrices without a test score, 120 returned neither and 4,528 have no saved record yet.

**Incomplete measurements**

Other loading or scoring problems (82) · Incompatible checkpoint layout (37) · No validated forward pass or tokenizer (22) · Unrecognized projections (1)

Across 142,324 matrix and estimator rows, 12,785 diagnostics were flagged in 1,415 checkpoints. Flags remain visible even when both measurements exist.

[Models and training runs](models.csv) · [Plans, folders and Actions runs](folders.csv) · [All checkpoints](checkpoints.csv) · [Exceptions and matrix flags](exceptions.csv)

BBO-Pile scores measure transfer from optimization sequences to English text. Keep them separate from language-model runs. Dynamic ALiBi uses the publisher’s evaluation scale of 1. Its original spectra retain the packed gate and up projection.

## Coverage by family

| Family | Planned | Both | Matrices only | PPL only | Neither | No record | Flagged rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| AKIO | 2 | 2 | 0 | 0 | 0 | 0 | 13 |
| BBO-Pile | 24 | 24 | 0 | 0 | 0 | 0 | 183 |
| Chinese Pythia | 1,135 | 454 | 0 | 0 | 0 | 681 | 6,779 |
| Dongeng | 5 | 5 | 0 | 0 | 0 | 0 | 44 |
| Dynamic ALiBi | 20 | 20 | 0 | 0 | 0 | 0 | 10 |
| FrankLM | 2 | 0 | 2 | 0 | 0 | 0 | 3 |
| GPT-NeoX ordering | 3,970 | 123 | 0 | 0 | 0 | 3,847 | 716 |
| Lab Tiny PT-BR | 7 | 7 | 0 | 0 | 0 | 0 | 42 |
| NanoGPT | 50 | 50 | 0 | 0 | 0 | 0 | 216 |
| PyraLM | 5 | 0 | 4 | 0 | 1 | 0 | 122 |
| SimpleStories | 12 | 11 | 1 | 0 | 0 | 0 | 103 |
| Stage-BabyLM | 1,386 | 1,267 | 0 | 0 | 119 | 0 | 4,348 |
| Syrinx | 3 | 3 | 0 | 0 | 0 | 0 | 6 |
| Tilia Bractea | 3 | 3 | 0 | 0 | 0 | 0 | 43 |
| TinyTransformer | 15 | 0 | 15 | 0 | 0 | 0 | 157 |

## Run folders

Links open the saved results on each run’s branch. A partial folder contains only the saved subset. Submitted runs may be waiting or active. Folder counts can include retries.

| Plan | Actions run | Results | Records / planned | Both | Status |
|---|---|---|---:|---:|---|
| [pilot](pilot.csv) | [51691851592](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51691851592) | [Folder](https://github.com/CalculatedContent/rg_optimizers/tree/results/ww-standard-51691851592-1/experiments/ww_standard/results/51691851592-1/) | 24 / 24 | 21 | all records |
| [controls](controls.csv) | [51691933246](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51691933246) | [Folder](https://github.com/CalculatedContent/rg_optimizers/tree/results/ww-standard-51691933246-1/experiments/ww_standard/results/51691933246-1/) | 128 / 128 | 81 | all records |
| [alibi](alibi.csv) | [51691954392](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51691954392) | [Folder](https://github.com/CalculatedContent/rg_optimizers/tree/results/ww-standard-51691954392-1/experiments/ww_standard/results/51691954392-1/) | 20 / 20 | 0 | all records |
| [stage_rest](stage_rest.csv) | [51692000769](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51692000769) | [Folder](https://github.com/CalculatedContent/rg_optimizers/tree/results/ww-standard-51692000769-1/experiments/ww_standard/results/51692000769-1/) | 76 / 1,362 | 75 | partial |
| [zh_small](zh_small.csv) | [51692021389](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51692021389) | — | 0 / 454 | 0 | cancelled |
| [neox_small](neox_small.csv) | [51692321675](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51692321675) | — | 0 / 2,605 | 0 | cancelled |
| [zh_mid](zh_mid.csv) | [51692345232](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51692345232) | — | 0 / 227 | 0 | cancelled |
| [neox_mid](neox_mid.csv) | [51692374946](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51692374946) | — | 0 / 612 | 0 | cancelled |
| [zh_wide](zh_wide.csv) | [51692410405](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51692410405) | — | 0 / 227 | 0 | cancelled |
| [neox_wide](neox_wide.csv) | [51692437827](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51692437827) | — | 0 / 527 | 0 | cancelled |
| [zh_large](zh_large.csv) | [51692460947](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51692460947) | — | 0 / 227 | 0 | cancelled |
| [neox_large](neox_large.csv) | [51692483878](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51692483878) | — | 0 / 226 | 0 | cancelled |
| [control_resume](control_resume.csv) | [51726722823](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51726722823) | [Folder](https://github.com/CalculatedContent/rg_optimizers/tree/results/ww-standard-51726722823-1/experiments/ww_standard/results/51726722823-1/) | 47 / 47 | 24 | all records |
| [alibi_resume](alibi_resume.csv) | [51726772304](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51726772304) | [Folder](https://github.com/CalculatedContent/rg_optimizers/tree/results/ww-standard-51726772304-1/experiments/ww_standard/results/51726772304-1/) | 20 / 20 | 20 | all records |
| [stage_resume](stage_resume.csv) | [51726792591](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51726792591) | [Folder](https://github.com/CalculatedContent/rg_optimizers/tree/results/ww-standard-51726792591-1/experiments/ww_standard/results/51726792591-1/) | 1,290 / 1,290 | 1,171 | all records |
| [zh_small](zh_small.csv) | [51726824684](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51726824684) | [Folder](https://github.com/CalculatedContent/rg_optimizers/tree/results/ww-standard-51726824684-1/experiments/ww_standard/results/51726824684-1/) | 454 / 454 | 454 | all records |
| [neox_small](neox_small.csv) | [51890662077](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51890662077) | — | 123 / 2,605 | 123 | partial |
| [zh_mid](zh_mid.csv) | [51890686563](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51890686563) | — | 0 / 227 | 0 | cancelled |
| [neox_mid](neox_mid.csv) | [51890710347](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51890710347) | — | 0 / 612 | 0 | cancelled |
| [zh_wide](zh_wide.csv) | [51890733437](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51890733437) | — | 0 / 227 | 0 | cancelled |
| [neox_wide](neox_wide.csv) | [51890758059](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51890758059) | — | 0 / 527 | 0 | cancelled |
| [zh_large](zh_large.csv) | [51890782662](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51890782662) | — | 0 / 227 | 0 | cancelled |
| [neox_large](neox_large.csv) | [51890804342](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51890804342) | — | 0 / 226 | 0 | cancelled |

## Checks

Test perplexity is recomputed from saved negative log likelihoods on 16,384 disjoint targets. Each recorded projection must have one MLE and one Slope-MP row. Coverage measures row availability. It does not certify every fit or every layer. A missing optional training corpus does not invalidate test perplexity.

A scoring retry can reuse earlier matrix rows only for the exact checkpoint when the source, expected and downloaded weight digests match. The folder table separates these pairs from newly computed rows. A skipped retry preserves any earlier spectral measurements.

The checkpoint table retains the first result with the most complete measurement coverage. Score magnitude and fit quality never select a result. In the exceptions file, `selected` identifies the attempt counted above. See individual records for per-window values and the corresponding Parquet files for all fit diagnostics.
