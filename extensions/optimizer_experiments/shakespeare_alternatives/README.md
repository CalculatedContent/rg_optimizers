# Two versions of the Shakespeare section

Open `one_page/Shakespeare_One_Page.pdf` for the side-by-side comparison of SGD with momentum and step-length-corrected AdamW. Open `two_pages/Shakespeare_Two_Pages.pdf` for the accuracy and perplexity trajectories and the comparison with standard AdamW. The files preserve the parent paper’s section, figure, table and page numbers.

## Compile either version

From the **one_page** folder, run the following command twice, or choose the same main file in Overleaf.

```sh
pdflatex -interaction=nonstopmode -halt-on-error Shakespeare_One_Page.tex
```

Use `Shakespeare_Two_Pages.tex` in **two_pages** for the longer version. Each folder contains the complete standalone LaTeX and every figure it uses. To insert an option into the RG manuscript, copy that option’s `shakespeare_experiments.tex` and its `optimizer_images/` files into the existing optimizer extension. Both options fill the same section slot. Pick one when building the manuscript.

## Read the trajectories

The two-page section includes the original early validation figure. It used `sqrt(k)/(D+0.02)`. Its companion recomputes those same checkpoints with `(k/N)/(D+0.02)`. All other model means in both sections use the relative-tail rule. The early accuracy intervals use Student's t with four degrees of freedom. The late panels show one standard error across the five seeds. The held-out test measures cover 20k through 100k in steps of 500. Source datasets, fit selections and measurements are described in each reproduction subfolder.

The original [archived vector figure](https://github.com/CalculatedContent/rg_optimizers/blob/5703e5f10c2551ee6164fad7498c0162216ddc1d/short_test_adamw_graft/experiments/2026-11-24_sgdm_replay/analysis/stepwise_accuracy_alpha_20261128/SGDM_Shakespeare_Accuracy_vs_Alpha_Every_500_Updates.pdf) is included directly. The current plots and tables can be generated from the supplied inputs on a CPU using the commands below, from this directory.

```sh
python -m pip install -r reproduction/requirements.txt
python reproduction/rebuild.py
```
