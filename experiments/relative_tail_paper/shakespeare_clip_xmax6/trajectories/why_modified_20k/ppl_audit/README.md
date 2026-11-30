# Where test perplexity bottoms

The published AdamW plot starts at 20,000 updates. Its star marks the lowest **five-seed mean in that window**. Modified AdamW reaches mean test PPL 5.11127 ± 0.01583 at the left boundary and 6.52000 ± 0.02865 at 100,000. Every individual seed reaches a slightly lower test PPL later in that window. [Published paper section](https://github.com/CalculatedContent/rg_optimizers/blob/c607a5f8be22219fd3767d75f34d9f9adf922be9/extensions/optimizer_experiments/shakespeare_experiments.tex) · [Original continuation measurements](https://github.com/CalculatedContent/rg_optimizers/blob/c607a5f8be22219fd3767d75f34d9f9adf922be9/experiments/relative_tail_paper/shakespeare_long_adamw/results/seed_trajectories.csv)

| Modified seed | Best original validation step through 20k | Lowest original test PPL step in 20k–100k |
|---:|---:|---:|
| 1340 | 20,000 | 21,500 |
| 1341 | 16,000 | 21,000 |
| 1342 | 19,000 | 21,500 |
| 1343 | 17,000 | 23,500 |
| 1344 | 15,500 | 25,500 |

Original validation histories favor a slightly earlier stopping time. Mean validation PPL reaches its lowest value at 16,500, 4.36446 versus 4.37465 at 20,000. Using each seed's validation winner yields mean **test** PPL 5.09187 ± 0.01493. Four seeds selected earlier checkpoints and improved their test PPL. The fifth selected 20,000. Original early test observations cover all five seeds at 2,000 and 20,000 only. [Original five-seed metrics](https://github.com/CalculatedContent/rg_optimizers/blob/c607a5f8be22219fd3767d75f34d9f9adf922be9/experiments/relative_tail_paper/shakespeare/results/original_seeds.csv)

A separate replay recorded early test PPL every 500 steps. Its minimum mean occurs at 16,000 (5.09255 ± 0.03178), versus 5.13495 ± 0.04000 at its own 20,000. Every replay seed gives lower test PPL at 16,000. Seeds 1340–1342 exactly reproduced the archived run states. Seeds 1343–1344 are numerical reproductions. The early replay gives a descriptive time range where performance is strong. [Replay metrics and individual run provenance](https://github.com/CalculatedContent/rg_optimizers/blob/c607a5f8be22219fd3767d75f34d9f9adf922be9/experiments/relative_tail_paper/shakespeare/results/replay_seeds.csv)

The accompanying script produces the comparison from those three CSV files. Run it from the repository's `experiments/relative_tail_paper/` directory, giving directories that contain each source table.

```sh
python shakespeare_clip_xmax6/trajectories/why_modified_20k/ppl_audit/audit_window.py shakespeare/results shakespeare_long_adamw/results /tmp/early_endpoint_check.csv
```
