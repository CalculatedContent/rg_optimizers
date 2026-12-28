# Open-Sci v0.01 1.3B training trajectories

[Checkpoint inventory](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52295740352) · [C4 weight comparison](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52295866496) · [Pinned revisions](plan.json)

Eight corpora, nine trajectories, 333 distinct saves. Each trajectory has 36 numbered checkpoints from 2,000 through 72,000 and a separate main release at 72,661. The C4 warmup 10k and 20k trajectories each have the 5,440-wide MLP used by this size. Their conversion paths contain inconsistent size names. We check the configuration, tensor shapes and actual parameter count. All 37 weights in the nominal 1.3B C4 warmup 25k repository match the 1.7B C4 repository and use width 8,192. They belong on the 1.7B rung.

Each worker verifies the pinned model and config before scoring 64 × 256 WikiText-2 test targets with the local Open-Sci adapter. The original test input and label digests gate WeightWatcher 0.9.5. Both estimators share the spectrum for each of 169 matrices including the tied token embedding once. Individual fit gaps are recorded. Training curves omit only the first numbered save and analyze releases separately.

The first nine shards cover the releases. The other shards process three numbered saves each, starting from the end of training. Measurement and publication use the existing serial queue.
