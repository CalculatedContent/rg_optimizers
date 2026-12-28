# Open-Sci v0.01 • WeightWatcher size ladder

Each size covers C4, Pile, SlimPajama, FineWeb-Edu, DCLM, Nemotron-CC-HQ, HPLT 2.0 and CommonCorpus. All measurements use the same 16,384 WikiText-2 test targets, the fast CPU solver in WeightWatcher 0.9.5, MLE and Slope-MP. The first numbered checkpoints are saved and excluded from the training plots. The publisher releases are evaluated separately. Tied token weights count once.

| Model size | Numbered weights in plan | Releases | Experiment |
| --- | ---: | ---: | --- |
| 130M | 276 | 8 | [Results and data](../opensci_seven/) · [Averaging methods](../opensci_seven/averages/) |
| 400M | 274 | 8 | [Experiment and coverage](../opensci_400m/) · [Measurement jobs](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52241503237) |

The 400M publishing job adds the verified data links, all plots, a cross-size comparison, and the report to its experiment folder after the measurements finish. Each size uses peak learning rates of 0.006 for C4 and DCLM and 0.004 for the other six runs.

## 130M training and query results

[Training analysis PDF](130m/OpenSci_130M_training_analysis.pdf) · [Whole-model averages PDF](130m/OpenSci_130M_averages.pdf) · [All model averages CSV](130m/OpenSci_130M_model_alpha.csv)

![Release and training comparison](130m/OpenSci_130M_comparison.jpg)
![Query spectra across training](130m/OpenSci_130M_queries.jpg)

## 130M averages and perplexity

![Averaging schemes over training](130m/OpenSci_130M_averages_by_step.jpg)
![Alpha against test perplexity](130m/OpenSci_130M_alpha_vs_PPL.jpg)
