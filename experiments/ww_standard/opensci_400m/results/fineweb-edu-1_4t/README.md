# Open-Sci 400M on FineWeb-Edu

33 numbered checkpoints and one release passed the 16,384-target WikiText-2 test. Release perplexity was **30.208**. The lowest measured perplexity was **30.208** at `main`.

[Scores](scores.csv) · [Means](means.csv) · [Trends](trends.csv) · [Matrix table](matrices.csv.gz) · [Model](https://huggingface.co/open-sci/open-sci-ref-v0.01-0.4b-fineweb-edu-1.4t-300B-4096)

## Training curves

![Training through the final numbered checkpoint](training.jpg)

## Mean α against test perplexity

![Test perplexity plotted against mean alpha](perplexity.jpg)

## Variation among blocks

![Block quartiles and means](blocks.jpg)

## Final release by block

![Final keys and queries](release.jpg)

## Individual matrices

![Per-block keys and queries](layers.jpg)

[All training sets and protocol](../../README.md)
