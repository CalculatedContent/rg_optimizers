"""Verify the complete five-seed grids and summarize original per-layer measurements."""
import csv
import importlib.util
import json
import math
from pathlib import Path
from statistics import fmean, stdev

ROOT = Path(__file__).resolve().parent
ADAMH = ROOT.parent / "2026-12-04_adamh"
ARMS = json.loads((ROOT/"arms.json").read_text())
SEEDS = range(1340, 1345)
STEPS = range(0, 20001, 500)
T95 = 2.7764451051977987


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, fields):
    result = {"n_seeds": len(rows)}
    for field in fields:
        values = [r[field] for r in rows if r[field] is not None]
        if len(values) == 5:
            result[field] = fmean(values)
            result[field+"_ci95_half"] = stdev(values)*T95/math.sqrt(5)
        else:
            result[field] = result[field+"_ci95_half"] = None
    return result


def plot(trajectory, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.cm import ScalarMappable
    norm = LogNorm(vmin=500, vmax=20000)
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import MaxNLocator

    def draw(axes, arm, name, col):
        trained, initial = axes
        rows = [r for r in trajectory if r["arm"] == arm]
        finite = [r for r in rows if r["alpha_k_over_M"] is not None]
        for r in finite:
            step = r["step"]
            ax = trained if step else initial
            color = plt.cm.viridis(norm(step)) if step else "#344f62"
            ax.errorbar(r["alpha_k_over_M"], r["test_ppl"], xerr=r["alpha_k_over_M_ci95_half"],
                        yerr=r["test_ppl_ci95_half"], fmt="o", ms=3.2, lw=.7,
                        capsize=1.2, ecolor=color, color=color, alpha=.78)
        for ax in axes:
            ax.grid(axis="y", lw=.55, alpha=.26)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlabel("k/M-weighted mean layer α", fontsize=9)
            if col == 0:
                ax.set_ylabel("Test perplexity", fontsize=9)
        # If alpha is unavailable at the actual test minimum, omit the marker.
        best = min(rows, key=lambda r: r["test_ppl"])
        if best["alpha_k_over_M"] is not None:
            ax = trained if best["step"] else initial
            ax.scatter(best["alpha_k_over_M"], best["test_ppl"], facecolors="white",
                       edgecolors="#233c50", marker="D", s=34, zorder=4)
        trained.axvline(2, color="#8295a0", lw=.7, ls="--")
        trained.set_title(name.replace(" (", "\n("), loc="left", fontweight="bold", fontsize=11)
        initial.set_title("Initialization (step 0)", loc="left", fontweight="bold", fontsize=10, pad=5)
        initial.yaxis.set_major_locator(MaxNLocator(3))
        if not any(r["step"] == 0 for r in finite):
            initial.text(.5, .5, "Incomplete layer fits at initialization", ha="center",
                         va="center", fontsize=8, transform=initial.transAxes)

    def page(arms, mobile):
        fig, axes = plt.subplots(2, len(arms), squeeze=False, figsize=(4.65,7.25) if mobile else (9.2,6.7),
                                 sharex="row", sharey="row", gridspec_kw={"height_ratios":[3.3,1]})
        left = .16 if mobile else .09
        fig.subplots_adjust(left=left, right=.96, top=.77, bottom=.16, wspace=.18, hspace=.76)
        fig.text(left,.946,"Tiny Shakespeare · five seeds",fontsize=15 if mobile else 18,fontweight="bold")
        for col,(arm,name) in enumerate(arms):
            draw(axes[:,col], arm, name, col)
        cax=fig.add_axes([left,.870,.70 if mobile else .50,.014])
        cb=fig.colorbar(ScalarMappable(norm=norm,cmap="viridis"),cax=cax,orientation="horizontal")
        cb.set_ticks([500,2000,10000,20000],labels=["500","2k","10k","20k"])
        cb.minorticks_off()
        cb.ax.tick_params(labelsize=8)
        cax.set_title("Training updates",fontsize=8,loc="left",pad=3)
        fig.text(left,.065,"Bars show pointwise 95% t intervals across seeds.",fontsize=8.5)
        fig.text(left,.038,"Diamonds mark the lowest mean test perplexity.",fontsize=8.5)
        return fig

    fig = page(list(ARMS.items()), mobile=False)
    fig.savefig(out/"alpha_vs_test_perplexity.png", dpi=190)
    plt.close(fig)
    with PdfPages(out/"alpha_vs_test_perplexity.pdf") as pdf:
        for arm in ARMS.items():
            fig = page([arm], mobile=True)
            pdf.savefig(fig)
            plt.close(fig)


def main():
    spec = importlib.util.spec_from_file_location("archived_adamh_analysis", ADAMH/"analyze.py")
    previous = importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
    out=ROOT/"analysis";out.mkdir(exist_ok=True)
    metrics=[];matrix=[];selected=[]
    for arm in ARMS:
        for seed in SEEDS:
            folder=ROOT/"runs"/arm/f"seed_{seed}"
            result=previous.read_result(folder/"result.json",arm,seed)
            for row in result["history"]:
                step=row["step"]
                spectral,layers=previous.spectrum_rows(seed,step,row["alpha"])
                for m,layer in zip(row["alpha"]["matrices"],layers):
                    fit=m["fits"][0] if m["fits"] else {}
                    if layer["valid"] and layer["N"]!=fit["M"]:
                        raise ValueError("Number of eigenvalues does not match M")
                    matrix.append(dict(arm=arm,seed=seed,step=step,matrix=layer["matrix"],alpha=layer["alpha"],
                                       k=layer["k"],M=fit.get("M"),N=fit.get("N"),D=layer["D"],valid=layer["valid"],
                                       status=layer["status"],xmin=layer["xmin"],xmax=layer["xmax"]))
                values=dict(arm=arm,seed=seed,step=step,alpha_k_over_M=spectral["alpha_k_over_n"],
                            **previous.split_scores(row),valid_matrices=spectral["valid_fits"])
                for split in ("validation","test"):
                    if row[split]["evaluated_targets"]!=55769:
                        raise ValueError("Unexpected held-out split")
                metrics.append(values)
                if step==result["validation_selected"]["step"]:
                    selected.append(values)
    fields=["alpha_k_over_M",*previous.METRICS]
    trajectories=[];status={"arms":{},"step_grid":list(STEPS),"seeds":list(SEEDS),"interval":"Pointwise two-sided Student t, df=4"}
    for arm in ARMS:
        for step in STEPS:
            rows=[r for r in metrics if r["arm"]==arm and r["step"]==step]
            if sorted(r["seed"] for r in rows)!=list(SEEDS):
                raise ValueError("Incomplete seed coverage")
            trajectories.append(dict(arm=arm,step=step,**summarize(rows,fields)))
        complete=[r for r in trajectories if r["arm"]==arm]
        chosen=[r for r in selected if r["arm"]==arm]
        status["arms"][arm]=dict(endpoint=complete[-1],observed_test_minimum=min(complete,key=lambda r:r["test_ppl"]),
                                   minimum_mean_validation=min(complete[1:],key=lambda r:r["validation_ppl"]),
                                   validation_selected_per_seed=summarize(chosen,fields),
                                   incomplete_spectra=sum(r["valid_matrices"]!=18 for r in metrics if r["arm"]==arm))
    write_csv(out/"per_seed.csv",metrics);write_csv(out/"per_matrix.csv",matrix)
    write_csv(out/"trajectory.csv",trajectories);write_csv(out/"validation_selected.csv",selected)
    (out/"summary.json").write_text(json.dumps(status,indent=2,allow_nan=False)+"\n")
    plot(trajectories,out)


if __name__=="__main__":
    main()
