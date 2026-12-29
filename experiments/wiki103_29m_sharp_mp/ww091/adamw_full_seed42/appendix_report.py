"""ICML appendix summaries for one Modern-29M validation-selected checkpoint."""


def make_report(out, rows):
    import csv

    import matplotlib as mpl
    import numpy as np

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    names = {
        "WWFit": "WWFit (MLE)",
        "Slope_MP": "Slope MP",
        "Silverstein": "Silverstein",
        "Thamm_MLE": "Historical MLE",
    }
    roles = ("Q", "K", "V", "O", "MLP_IN", "MLP_GATE", "MLP_OUT")
    ids = {f"L{i}_{role}": role for i in range(6) for role in roles}
    data = {
        (r["matrix"], r["method"]): r for r in rows if r["matrix"] in ids and r["method"] in names
    }
    steps = {int(r["step"]) for r in data.values()}
    if len(steps) != 1 or len(data) != sum(
        r["matrix"] in ids and r["method"] in names for r in rows
    ):
        raise ValueError(
            "Expected one validation-selected checkpoint and unique matrix/method pairs"
        )
    step = steps.pop()

    def finite(x):
        return x is not None and np.isfinite(x)

    def eligible(r):
        return r.get("test_status") == "ok" and all(
            finite(r.get(k)) for k in ("alpha", "ks", "loglog_rmse", "k_test")
        )

    ok = {m: {a for a in ids if eligible(data.get((a, m), {}))} for m in names}
    metrics = (
        "alpha",
        "k_test",
        "ks",
        "loglog_rmse",
        "k_keep",
        "energy_keep",
        "erg_gap_old",
        "erg_gap_new",
    )
    summary = []
    for baseline in ("WWFit", "Thamm_MLE"):
        methods = (baseline, "Slope_MP", "Silverstein")
        for group in ("backbone", "QK", *roles):
            pool = {
                a
                for a, role in ids.items()
                if group == "backbone" or (group == "QK" and role in ("Q", "K")) or role == group
            }
            same = sorted(pool.intersection(*(ok[m] for m in methods)))
            for m in methods:
                subset = [data[a, m] for a in same]
                s = {
                    "baseline": baseline,
                    "group": group,
                    "method": m,
                    "step": step,
                    "expected": len(pool),
                    "eligible": len(ok[m] & pool),
                    "matched": len(same),
                    "matrices": " ".join(same),
                }
                for k in metrics:
                    vals = [r[k] for r in subset if finite(r.get(k))]
                    if k.startswith("erg_gap"):
                        vals = np.abs(vals)
                    key = ("median_abs_" if k.startswith("erg_gap") else "median_") + k
                    s[key] = float(np.median(vals)) if len(vals) else None
                    s["n_" + k] = len(vals)
                for d in ("pass", "fail", "unresolved"):
                    s[d] = sum(r.get("decision") == d for r in subset)
                s["unavailable"] = len(same) - s["pass"] - s["fail"] - s["unresolved"]
                summary.append(s)
    with (out / "matched.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    def fmt(x):
        return "--" if x is None else f"{x:.3f}"

    def line(s):
        n = s["matched"]
        tested = n - s["unavailable"]
        k = s["median_k_test"]
        fields = [
            names[s["method"]],
            f"{s['eligible']}/42",
            str(n),
            fmt(s["median_alpha"]),
            f"{k:g}" if n else "--",
            fmt(s["median_ks"]),
            fmt(s["median_loglog_rmse"]),
            f"{s['pass']}/{tested}" if tested else "--",
            str(s["unresolved"]) if tested else "--",
        ]
        return " & ".join(fields) + r" \\"

    val = next(
        (r["validation_ppl"] for r in data.values() if finite(r.get("validation_ppl"))), None
    )
    selection = f"step {step:,}" + (f", validation perplexity {val:.3f}" if val is not None else "")
    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Tail fits for WikiText-103 Modern-29M at the saved validation minimum ("
        + selection
        + r"). "
        r"The Fits column counts eligible matrices among the 42 backbone projections. Each block reports medians for the "
        r"matrices shared by its three methods. The Modes column counts tested eigenvalues. KS measures "
        r"the two-sided conditional tail distance. RMSE measures log survival error at midranks. Silverstein "
        r"estimates a population exponent. A test passes if its bootstrap lower bound reaches 0.05. "
        r"Denominators include unresolved tests (Open). The lower block uses the historical "
        r"MLE cutoff search from Appendix D.}",
        r"\small\setlength{\tabcolsep}{4pt}\begin{tabular}{@{}lrrrrrrrr@{}}\hline",
        r"Method & Fits & Matched & $\alpha$ & Modes & KS & RMSE & Passes & Open \\ \hline",
    ]
    for s in summary:
        if s["group"] == "backbone":
            if s["method"] == "Thamm_MLE":
                tex.append(r"\hline")
            tex.append(line(s))
    tex += [r"\hline\end{tabular}", r"\end{table*}"]
    with mpl.rc_context(
        {"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
    ):
        fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.25), sharey=True)
        fig.subplots_adjust(left=0.095, right=0.987, bottom=0.21, top=0.74, wspace=0.11)
        for ax, role, title in zip(axes, ("K", "Q"), ("Keys (K)", "Queries (Q)")):
            ax.axhline(2, color="#61728a", lw=0.8, ls="--", zorder=1)
            for j, (m, c, marker) in enumerate(
                zip(("WWFit", "Slope_MP", "Silverstein"), ("#d93520", "#005ec2", "#007a50"), "os^")
            ):
                keys = [f"L{i}_{role}" for i in range(6)]
                y = [data[a, m]["alpha"] if a in ok[m] else np.nan for a in keys]
                label = names[m] + (" (population)" if j == 2 else "")
                ax.scatter(
                    np.arange(6) + (j - 1) * 0.18,
                    y,
                    label=label,
                    color=c,
                    s=22,
                    marker=marker,
                    zorder=3,
                )
            ax.set(title=title, xticks=np.arange(6), xlim=(-0.5, 5.5), xlabel="Transformer block")
            ax.grid(axis="y", color="#e2e8f0", lw=0.5)
            ax.margins(y=0.12)
        axes[0].set_ylabel(r"Exponent $\alpha$")
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="upper center",
            ncol=3,
            frameon=False,
            handletextpad=0.2,
        )
        fig.savefig(out / "attention.pdf", metadata={"CreationDate": None})
        plt.close(fig)
    tex += [
        r"\IfFileExists{attention.pdf}{%",
        r"\begin{figure*}[t]\centering",
        r"\includegraphics[width=\textwidth]{attention.pdf}",
        r"\caption{Key and query exponents at step "
        + f"{step:,}"
        + r" of WikiText-103 Modern-29M. "
        r"Each point shows one eligible fit. Missing points denote unavailable tests. WWFit and Slope MP "
        r"estimate the sample exponent. Silverstein estimates the population exponent. The dashed line marks $\alpha=2$.}",
        r"\end{figure*}}{}",
    ]
    (out / "appendix.tex").write_text("\n".join(tex) + "\n")
