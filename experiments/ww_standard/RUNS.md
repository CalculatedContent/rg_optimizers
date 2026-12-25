# WeightWatcher pretraining ladders

[Verified coverage](STATUS.md) · [Training runs and models](models.csv) · [Results folders](folders.csv) · [Checkpoints](checkpoints.csv) · [Problems and fit diagnostics](exceptions.csv)

## Perplexity-first restart

The sweep covers 6,639 unique entries in 217 repositories. At the restart, 177 entries already had test perplexity and both estimators. Their results remain in the original folders. The replacements cover the other 6,462 entries once each, including 66 that only need a score to pair with saved spectra. The plans retain the original weight revisions, evaluation splits and context lengths.

Each checkpoint must pass the [16,384-target test](README.md#required-test-perplexity) before matrix analysis. A failed preflight records a reason and skips spectral work. The queue runs one collection at a time. The [restart manifest](restarts.csv) lists all replacement IDs, source commits and checkpoint counts.

| Plan | Entries | Score only | Actions run | Source commit |
|---|---:|---:|---|---|
| [Unfinished controls](control_resume.csv) | 47 | 46 | [51726722823](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51726722823) | [c46ae31b](https://github.com/CalculatedContent/rg_optimizers/commit/c46ae31b6249553dd7ad6424d7b47efde26a4a30) |
| [Dynamic ALiBi scores](alibi_resume.csv) | 20 | 20 | [51726772304](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51726772304) | [7ec24e72](https://github.com/CalculatedContent/rg_optimizers/commit/7ec24e727751ebf1f8abce60de769b49de0f7a38) |
| [Stage-BabyLM unfinished steps](stage_resume.csv) | 1,290 | 0 | [51726792591](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51726792591) | [068c5602](https://github.com/CalculatedContent/rg_optimizers/commit/068c5602d4511423641749faedb6c72e3a3eb7e8) |
| [Chinese Pythia 14M and 70M](zh_small.csv) | 454 | 0 | [51726824684](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51726824684) | [e6885f13](https://github.com/CalculatedContent/rg_optimizers/commit/e6885f1313a32ad0b6041d45b385017b884a3ce7) |
| [NeoX ordering 14M to 70M](neox_small.csv) | 2,605 | 0 | [51726844502](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51726844502) | [7da01239](https://github.com/CalculatedContent/rg_optimizers/commit/7da012393ce1f062d494fc928cf7fdc2eda006ab) |
| [Chinese Pythia 160M](zh_mid.csv) | 227 | 0 | [51726863315](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51726863315) | [ed3fba0a](https://github.com/CalculatedContent/rg_optimizers/commit/ed3fba0a57fe0fdf83ab3bf37c2cd12f59dc6ecf) |
| [NeoX ordering 160M](neox_mid.csv) | 612 | 0 | [51726881569](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51726881569) | [030d7f3f](https://github.com/CalculatedContent/rg_optimizers/commit/030d7f3f5517e8ea1f755fed89359742d1cd4e5c) |
| [Chinese Pythia 410M](zh_wide.csv) | 227 | 0 | [51726902796](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51726902796) | [2672aa87](https://github.com/CalculatedContent/rg_optimizers/commit/2672aa879934c0e18680db3658c355ec342a57ad) |
| [NeoX ordering 410M](neox_wide.csv) | 527 | 0 | [51726922752](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51726922752) | [04e6dcb3](https://github.com/CalculatedContent/rg_optimizers/commit/04e6dcb339ace2a153843d36635a9fd8f734a709) |
| [Chinese Pythia 1.4B](zh_large.csv) | 227 | 0 | [51726943394](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51726943394) | [6416baab](https://github.com/CalculatedContent/rg_optimizers/commit/6416baabb76a24935c99d559fcdde02ffd77ef02) |
| [NeoX ordering 1B](neox_large.csv) | 226 | 0 | [51726962234](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51726962234) | [50cce3af](https://github.com/CalculatedContent/rg_optimizers/commit/50cce3af98aedf30508ee79c2c825621998588ee) |

## What was saved before the restart

The [cancellation job](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51726279744) stopped the eight pending runs and the remaining Stage-BabyLM collection. It has been removed. Its IDs were restricted to the nine original runs below.

| Original folder | Returned | With test and spectra | Disposition |
|---|---:|---:|---|
| [Pilot](https://github.com/CalculatedContent/rg_optimizers/tree/results/ww-standard-51691851592-1/experiments/ww_standard/results/51691851592-1) | 24 | 21 | Recovered after the archive push failed |
| [Controls](https://github.com/CalculatedContent/rg_optimizers/tree/results/ww-standard-51691933246-1/experiments/ww_standard/results/51691933246-1) | 128 | 81 | 46 spectral records retained for scoring, one load failure |
| [Dynamic ALiBi](https://github.com/CalculatedContent/rg_optimizers/tree/results/ww-standard-51691954392-1/experiments/ww_standard/results/51691954392-1) | 20 | 0 | Retained 20 spectral records for scoring |
| [Stage-BabyLM partial](https://github.com/CalculatedContent/rg_optimizers/tree/results/ww-standard-51692000769-1/experiments/ww_standard/results/51692000769-1) | 76 | 75 | Both uploaded shards preserved, including 20 records from the interrupted worker |

The 1,290 Stage-BabyLM restart entries include 1,286 previously unreturned steps and four checkpoints with incompatible layouts. The eight cancelled Chinese Pythia and NeoX runs had no worker output. Their replacements use the same plans.

## Scoring details

- The [BBO-Pile pins](bbo_resume.csv) identify the original weights, tokenizer and training configurations. The publisher’s [conversion code](https://github.com/syne-tune/bbo-pile/blob/bb673a90b64024222cbd7895844cc3a313e39e20/training/huggingface_conversion.py#L69) and training configurations specify rotary base 1,000,000. The loader records the supplied setting and the effective configuration. The tokenizer maps 1,817 of 16,384 WikiText-2 test targets to the unknown token. Keep this out-of-domain test separate from language models.
- The [Dynamic ALiBi adapter](dynamic_alibi.py) follows the [publisher’s evaluation path](https://github.com/Lanni-ni/forgetting-transformer/blob/9849a9fb449d4bb278b2d3ff601c59d05435d935/eval_blimp_fast.py#L104-L107). It uses a scale of 1 because the training counter was absent from the checkpoint. The original spectral records have a packed gate and up projection. The coverage report retains those flags.
- Older summaries sometimes mark a record failed because training data were missing. The coverage tables use actual test NLLs and per-matrix records. A fit flag never selects which scores to keep.

## Original submissions

The [original run ledger](runs.csv) remains intact. The first four rows below have saved results. The last eight rows are historical IDs for cancelled submissions.

| Plan | Entries | Actions run | Source commit |
|---|---:|---|---|
| [Stage-BabyLM pilot](./pilot.csv) | 24 | [51691851592](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51691851592) | [19615b96](https://github.com/CalculatedContent/rg_optimizers/commit/19615b965e195555a72abff78c1557c4bf2fd454) |
| [Size and training controls](./controls.csv) | 128 | [51691933246](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51691933246) | [cb10001a](https://github.com/CalculatedContent/rg_optimizers/commit/cb10001a50bdbf5fb553f91f3598366b53a399e7) |
| [Dynamic ALiBi](./alibi.csv) | 20 | [51691954392](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51691954392) | [7e8e290c](https://github.com/CalculatedContent/rg_optimizers/commit/7e8e290c86b596b390e98e99a3e9627d37401029) |
| [Stage-BabyLM remaining steps](./stage_rest.csv) | 1362 | [51692000769](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51692000769) | [89e92e7e](https://github.com/CalculatedContent/rg_optimizers/commit/89e92e7e7fe21df4fa96aca894eb8012fcfb274b) |
| [Chinese Pythia 14M and 70M](./zh_small.csv) | 454 | [51692021389](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51692021389) | [66acbb76](https://github.com/CalculatedContent/rg_optimizers/commit/66acbb76a73e34a28b999285a0fe89fdfe98863f) |
| [NeoX ordering 14M to 70M](./neox_small.csv) | 2605 | [51692321675](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51692321675) | [9f4b5f16](https://github.com/CalculatedContent/rg_optimizers/commit/9f4b5f16ac3d71a0dcb07b9d85f8ee319763ef96) |
| [Chinese Pythia 160M](./zh_mid.csv) | 227 | [51692345232](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51692345232) | [dbe9a759](https://github.com/CalculatedContent/rg_optimizers/commit/dbe9a7597d57a6e1ee17ba7a7d4d80b28099088c) |
| [NeoX ordering 160M](./neox_mid.csv) | 612 | [51692374946](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51692374946) | [4e3bd78d](https://github.com/CalculatedContent/rg_optimizers/commit/4e3bd78d2e4ae71f4d2a1cc87e22d7d5fdcba9a4) |
| [Chinese Pythia 410M](./zh_wide.csv) | 227 | [51692410405](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51692410405) | [d798ea50](https://github.com/CalculatedContent/rg_optimizers/commit/d798ea50a746d12c9ba5081dfd9cce13ea9a179d) |
| [NeoX ordering 410M](./neox_wide.csv) | 527 | [51692437827](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51692437827) | [b65816b1](https://github.com/CalculatedContent/rg_optimizers/commit/b65816b17233d65e00fda215e4d01c771c99cbe8) |
| [Chinese Pythia 1.4B](./zh_large.csv) | 227 | [51692460947](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51692460947) | [46bb001e](https://github.com/CalculatedContent/rg_optimizers/commit/46bb001eb25c78fcfa44ed9a7cd17a476a0cd6a4) |
| [NeoX ordering 1B](./neox_large.csv) | 226 | [51692483878](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51692483878) | [e1ecc781](https://github.com/CalculatedContent/rg_optimizers/commit/e1ecc781059a0d575fc0b6b5c4ab5111ba5ac847) |

The 6,511 training snapshots span 71 trajectories. The other 128 entries are endpoint controls. Nine gated Cultural TinyStories repositories were outside this inventory.
