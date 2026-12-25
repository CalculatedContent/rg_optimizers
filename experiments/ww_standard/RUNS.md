# WeightWatcher pretraining ladders · December 24, 2026

The 12 runs below cover 6,639 pinned entries from 217 Hugging Face repositories. There are 6,511 training snapshots across 71 trajectories and 128 controls from 11 additional series. Counts describe the submitted plans. Only measured rows with verified identities and inputs support comparisons.

One workflow runs at a time. Each uses one collection job at a time. The 24 pilot entries are excluded from the remaining Stage-BabyLM plan. The [first pilot](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51691255704) stopped during collection. Its replacement below uses bounded train sampling and validates the weight digest.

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

## Reading the results

- The collector runs WeightWatcher 0.9.4 at [8fcfe6d1](https://github.com/CalculatedContent/WeightWatcher/commit/8fcfe6d1b358b790921ea4e2d8050686bf1963d6) on attention and feed-forward projections. It separates Q and K and records MLE, Slope-MP, ERG gaps, trap counts, Gram effective rank and fit errors.
- Each available WikiText-2 split uses 16,384 target tokens per checkpoint. Compare checkpoints within a trajectory after verifying the target and tokenizer hashes. These probes measure transfer. Only Stage-BabyLM has a sample from the publisher’s training distribution. Exact exposure to that sample is unknown.
- Native NeoX snapshots can use a pinned same-size tokenizer and model configuration from the publisher when the local native recipe matches. The checkpoint weights always come from the planned revision. Custom layouts without a verified forward pass can yield spectra only.
- Inspect the reason and individual score fields in summary.csv. Missing training data alone flags the whole checkpoint even when its test scores and projection rows were collected. Keep errors and missing records visible. Check duplicate weights and input hashes across the two Stage-BabyLM plans before combining them.
- Each completed report produces an Actions artifact named `collection-<run_id>-<attempt>` with per-window NLLs in record.json, projection tables, environment files, plans, summary and SHA256SUMS. The archive job writes bounded exports to `results/ww-standard-<run_id>-<attempt>` under `results/<run_id>-<attempt>/`. Large files can be artifact-only. Download the full archive before expiry.

Nine Cultural TinyStories repositories require manual approval and are outside the public inventory.
