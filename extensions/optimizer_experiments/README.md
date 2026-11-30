# RG paper and optimizer insert

The integrated manuscript starts at `main.tex`. The separately compilable `RG_Optimizer_Extension.tex` contains all insert and appendix text and uses the integrated paper’s printed numbering. Both use the supplied v9 article preamble and figures. Run pdfLaTeX twice for references.

```sh
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error RG_Optimizer_Extension.tex
pdflatex -interaction=nonstopmode -halt-on-error RG_Optimizer_Extension.tex
```

The new mean uses the fitted fraction k/N and weight (k/N)/(D+0.02). Figure 15 uses this mean for the MLP runs. Figures 16–18 retain the original v9 layer measurements. Section 7.8 examines next-character prediction on Tiny Shakespeare. Figure 19 compares SGD with momentum and step-length-corrected AdamW in separate panels. Table 8 compares the three fitting rules for all optimizers. Appendix B identifies the data and gives the CPU reproduction instructions. The matched-seed uncertainty in the regenerated plots is one standard error across training seeds.

[Data and CPU figure scripts](https://github.com/CalculatedContent/rg_optimizers/tree/paper/relative-tail-extension/experiments/relative_tail_paper/v9_relative_tail) · [Tiny Shakespeare trajectories and original fit audit](https://github.com/CalculatedContent/rg_optimizers/tree/c723ca4bca90edf40ba93828fa87a3a3470f2d7c/experiments/relative_tail_paper/shakespeare_clip_xmax6/trajectories)

`RG_Integrated_Manuscript.tex` is the full manuscript in one editable file, with section inputs expanded. It uses the same external images. The companion figures ZIP retains the paths for an Overleaf or local build. To regenerate the two updated paper figures from the source ZIP, run the following from its top directory.

```sh
python -m pip install -r reproduction/requirements.txt
python reproduction/rebuild.py --paper .
```
