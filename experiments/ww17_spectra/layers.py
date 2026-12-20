"""Draw block-level WWFit and Slope MP comparisons from the archived matrices.

python layers.py results scale_results layers.pdf
python layers.py results scale_results layers.pdf --hybrid hybrid_results
Use '-' as the second argument to omit the scale batch. Installing PyMuPDF
enables PDF bookmarks. No weights are required.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

LABELS = {
    "transformer-muon": "Transformer++ 1B · Muon",
    "transformer-adamw": "Transformer++ 1B · AdamW",
    "gla-muon": "GLA 1B · Muon", "gla-adamw": "GLA 1B · AdamW",
    "pythia-410m": "Pythia 410M", "pythia-1p4b": "Pythia 1.4B",
    "pythia-6p9b": "Pythia 6.9B", "pythia-12b": "Pythia 12B",
    "qwen": "Qwen2.5 7B", "olmo": "OLMo 2 7B", "moonlight": "Moonlight 16B · base",
    "ijepa": "I-JEPA H/14", "vjepal": "V-JEPA 2 L", "vjepah": "V-JEPA 2 H",
    "dinov2": "DINOv2 Large", "dit256": "DiT XL/2 · 256", "dit512": "DiT XL/2 · 512",
}
SCALE = json.loads(Path(__file__).with_name("new.json").read_text())
HYBRID_FILE = Path(__file__).with_name("hybrid.json")
if not HYBRID_FILE.is_file():
    HYBRID_FILE = HYBRID_FILE.parent.parent / "hybrid" / "hybrid.json"
HYBRID = json.loads(HYBRID_FILE.read_text()) if HYBRID_FILE.is_file() else {}
KIMI_MLA = {3, 7, 11, 15, 19, 23, 26}
ORDER = [
    "transformer-muon", "transformer-adamw", "gla-muon", "gla-adamw", "pythia-410m",
    "pythia-1p4b", "pythia-6p9b", "pythia-12b", "qwen", "q25-14b", "q25-32b",
    "q25-72b", "q3-8b", "q3-32b", "q35-9b", "q35-27b", "q4-35b", "olmo", "olmo-32b",
    "moonlight", "moon-instruct", "kimi-48b", "ijepa",
    "vjepal", "vjepah", "vjepag", "dinov2", "dinog", "dit256", "dit512",
]
TITLES = {"K": "Keys (K)", "Q": "Queries (Q)", "KV_A": "Compressed KV input (A)",
          "KV_B": "Compressed KV output (B)"}
SHORT = {"K": "Keys", "Q": "Queries", "KV_A": "KV input", "KV_B": "KV output"}
INK, SUB, GRID, TEAL = "#112c42", "#405b70", "#dce5ec", "#207165"
METHODS = [("ww_alpha", "s", "#bb4032", "WWFit"), ("slope_alpha", "o", "#0464ae", "Slope MP")]


def read_results(path):
    data = pd.read_csv(path / "matrices.csv", low_memory=False)
    data = data[data.role.isin(TITLES)].copy()
    eligible = ((data.ww_status == "ok") & (data.slope_status == "ok")
                & (data.slope_k >= 1) & (data.slope_h >= 10))
    if not (eligible == data.paired).all():
        raise ValueError(f"Paired flags inconsistent in {path}")
    if not np.isfinite(data.loc[eligible, ["ww_alpha", "slope_alpha"]]).all().all():
        raise ValueError(f"Invalid exponent on an eligible row in {path}")
    data["block"] = data.matrix.str.extract(r"\.(\d+)\.", expand=False).astype(int)
    data["predictor"] = data.matrix.str.startswith("predictor.")
    return data


def components(key, group):
    """Partition a checkpoint into components with a common layout and block scale."""
    kq, latent = ("K", "Q"), ("Q", "KV_A", "KV_B")
    n = (SCALE.get(key) or HYBRID.get(key) or (None, None, None))[2]
    if key.startswith("vjepa"):
        for predictor, component in [(False, "encoder"), (True, "predictor")]:
            sub = group[group.predictor == predictor]
            count = (12 if predictor else n-12) if n else len(sub[sub.role == "Q"])
            yield component, sub, kq, list(range(count))
    elif key in ("q35-9b", "q35-27b", "q4-35b"):
        attention = "sparse attention (QSA)" if key == "q4-35b" else "full attention"
        for fourth, label in [(False, "Gated DeltaNet"), (True, attention)]:
            blocks = [i for i in range(n) if (i % 4 == 3) == fourth]
            yield label, group[group.block.isin(blocks)], kq, blocks
    elif key == "kimi-48b":
        for is_mla, label, roles in [(False, "KDA", kq), (True, "MLA", latent)]:
            blocks = [i for i in range(n) if (i in KIMI_MLA) == is_mla]
            yield label, group[group.block.isin(blocks)], roles, blocks
    else:
        roles = latent if key in ("moonlight", "moon-instruct") else kq
        yield "", group, roles, list(range(n or len(group[group.role == "Q"])))


def sections(data, names):
    if set(data.key) != set(names) or not set(names).issubset(ORDER):
        raise ValueError(f"Unexpected or missing checkpoints: {set(names) ^ set(data.key)}")
    for key in ORDER:
        if key not in names:
            continue
        group = data[data.key == key]
        grouped = 0
        for component, sub, roles, blocks in components(key, group):
            panels = {r: sub[sub.role == r].sort_values("block") for r in roles}
            if not blocks or any(list(p.block) != blocks for p in panels.values()):
                raise ValueError(f"Missing or duplicate block for {key} {component}")
            grouped += len(blocks) * len(roles)
            title = names[key] + (" · " + component if component else "")
            yield title, panels
        if grouped != len(group):
            raise ValueError(f"Unexpected projections or block IDs for {key}")


def reference(ax, vertical=False):
    (ax.axvline if vertical else ax.axhline)(2, lw=1.2, ls=(0, (2, 2)), color=TEAL, zorder=1)


def draw_panel(ax, role, d, top, bottom, last):
    b = d[d.paired]
    if len(d[["rows", "cols"]].drop_duplicates()) != 1:
        raise ValueError(f"Inconsistent dimensions for {role} in {d.key.iloc[0]}")
    shape = f"{d.rows.iloc[0]:,} × {d.cols.iloc[0]:,}"
    ax.text(0, 1.075, TITLES[role], weight="bold", fontsize=12.6, transform=ax.transAxes)
    ax.text(1, 1.075, f"{shape}    ·    {len(b)} of {len(d)} paired", ha="right",
            fontsize=10.1, color=SUB, transform=ax.transAxes)
    # Use absolute block indices. Empty locations for other attention types
    # stay white. Only disqualified matrices in this component receive bands.
    blocks = d.block.to_numpy()
    stride = np.min(np.diff(blocks)) if len(d) > 1 else 1
    ax.set_xlim(blocks[0]-.95*stride, blocks[-1]+.95*stride)
    ax.set_ylim(bottom, top)
    # Keep the reference tick visible even for unusually large WWFit outliers.
    interval = MaxNLocator(nbins=6, integer=True).tick_values(0, top)[1]
    ticks = np.arange(2, top, interval)
    if interval == 1:
        ticks = np.r_[1, ticks]
    ax.set_yticks(ticks)
    spacing = max(1, int(np.ceil((blocks[-1]-blocks[0])/16)))
    ticks = [blocks[0]]
    for block in blocks[1:-1]:
        if block-ticks[-1] >= spacing and blocks[-1]-block >= spacing*.75:
            ticks.append(block)
    if len(d) > 1:
        ticks.append(blocks[-1])
    ax.set_xticks(ticks)
    ax.tick_params(length=0, labelsize=9.6, pad=4.5)
    ax.set_ylabel("α", rotation=0, fontsize=13, labelpad=11, va="center")
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color("#bed0d9")
    for y in ax.get_yticks():
        if y != 2:
            ax.axhline(y, color=GRID, lw=.72, zorder=-2)
    reference(ax)
    for x in d.loc[~d.paired, "block"]:
        ax.axvspan(x-.46*stride, x+.46*stride, color="#e8edf1", lw=0, zorder=-3)
    span = (blocks[-1]-blocks[0])/stride + 1
    jitter = stride*min(.235, max(.095, .0048*span))
    size = min(39, 1470/span)
    for i, (col, marker, color, _) in enumerate(METHODS):
        ax.scatter(b.block + (jitter if i else -jitter), b[col], marker=marker, s=size,
                   color=color, linewidth=.55, edgecolors="white", zorder=3)
    if last:
        label = "Original block index" if not np.array_equal(blocks, np.arange(len(d))) else "Block index"
        ax.set_xlabel(label, fontsize=10.5, labelpad=5)


def summary(fig, panels):
    fig.text(.061, .205, "Mean α ± sample SD across eligible blocks", weight="bold", size=11.1)
    ax = fig.add_axes([.234, .074, .352, .104])
    ax.set_ylim(len(panels)-.5, -.5)
    reference(ax, vertical=True)
    ax.set_yticks([])
    ax.tick_params(length=0, labelsize=8.5, pad=2.5)
    ax.grid(axis="x", lw=.55, color=GRID)
    ax.set_axisbelow(True)
    low, high = .5, 3.5
    for j, (role, d) in enumerate(panels.items()):
        b = d[d.paired]
        v = .074 + .104*(1-(j+.5)/len(panels))
        fig.text(.061, v, SHORT[role], size=10.3, weight="bold", va="center")
        for i, (col, marker, color, label) in enumerate(METHODS):
            x = .68 + .185*i
            if j == 0:
                fig.text(x, .182, label, ha="center", weight="bold", color=color, size=10.3)
            caption = "No pairs"
            if len(b):
                mean = b[col].mean()
                sd = b[col].std(ddof=1) if len(b) >= 2 else None
                low, high = min(low, mean-(sd or 0)), max(high, mean+(sd or 0))
                ax.errorbar(mean, j+(.16 if i else -.16), xerr=sd, marker=marker, color=color,
                            capsize=2.4, elinewidth=1.25, ms=5.6, ls="none", mec="white", mew=.73)
                caption = f"{mean:.3f} ± {sd:.3f}" if sd is not None else f"{mean:.3f} (n = 1)"
            fig.text(x, v, caption, ha="center", va="center", fontsize=9.4, color=color)
    pad = .055*(high-low)
    interval = MaxNLocator(nbins=6, integer=True).tick_values(0, high-low)[1]
    ticks = np.arange(2, high+pad, interval)
    if 2-interval > low-pad:
        ticks = np.r_[np.arange(2-interval, low-pad, -interval)[::-1], ticks]
    ax.set_xticks(ticks)
    ax.set_xlim(low-pad, high+pad)


def detail(title, panels, page):
    fig = plt.figure(figsize=(8.55, 10.7))
    fig.text(.061, .957, title, fontsize=18.8, weight="bold")
    fig.text(.939, .959, f"{page:02d}", ha="right", fontsize=12, color=SUB)
    fig.text(.061, .920, "Power-law exponent α by transformer block", size=12, color=SUB)
    handles = [Line2D([], [], ls="", marker=m, mfc=c, mec="white", markersize=9.5, label=t)
               for _, m, c, t in METHODS]
    handles[0].set_label("WWFit (MLE)")
    handles.append(Line2D([], [], ls=(0, (2, 2)), lw=1.4, color=TEAL, label="α = 2"))
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.06, .876), ncol=3,
               frameon=False, fontsize=11.25, handlelength=1.3, handletextpad=.4,
               columnspacing=1.7, borderaxespad=0)
    for y in (.843, .238 if len(panels) == 2 else .230):
        fig.add_artist(Line2D([.06, .94], [y, y], transform=fig.transFigure, color=GRID, lw=.85))
    data = pd.concat(panels.values(), ignore_index=True)
    pairs = data[data.paired]
    peak = max(3, pairs[["ww_alpha", "slope_alpha"]].max().max())
    pad = (.065 if len(panels) == 3 else .042)*(peak-1)
    top, bottom = peak+pad, min(.75, 1-pad)
    positions = [(.588, .192), (.313, .192)] if len(panels) == 2 else [
        (.661, .124), (.478, .124), (.295, .124)]
    for j, ((role, d), (y, h)) in enumerate(zip(panels.items(), positions)):
        draw_panel(fig.add_axes([.116, y, .821, h]), role, d, top, bottom, j == len(panels)-1)
    summary(fig, panels)
    note = ("Gray bands mark blocks excluded from both estimates." if len(pairs) < len(data)
            else "All displayed blocks qualify for both estimators.")
    hits = int(pairs.slope_at_bound.eq(True).sum())
    if hits:
        note += f" Slope MP flagged {hits} of {len(pairs)} paired fits at a bound."
    else:
        note += " The vertical scale varies across pages."
    fig.text(.061, .023, note, fontsize=8.7, color=SUB)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("additional", help="Directory of scale results, or - to omit them")
    parser.add_argument("--hybrid", type=Path, help="Include the five additional Qwen and Kimi checkpoints")
    parser.add_argument("output", type=Path)
    parser.add_argument("--page-offset", type=int, default=0, help="Printed page offset for a separate introduction")
    args = parser.parse_args()
    names = dict(LABELS)
    data = read_results(args.original)
    if args.additional != "-":
        names.update({k: v[1] for k, v in SCALE.items()})
        data = pd.concat([data, read_results(Path(args.additional))], ignore_index=True)
    if args.hybrid is not None:
        if not HYBRID:
            raise FileNotFoundError("Missing hybrid.json")
        names.update({k: v[1] for k, v in HYBRID.items()})
        data = pd.concat([data, read_results(args.hybrid)], ignore_index=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": SUB, "ytick.color": INK, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.spines.left": False,
                         "axes.spines.bottom": False, "pdf.fonttype": 42})
    args.output.parent.mkdir(exist_ok=True, parents=True)
    bookmarks = []
    metadata = {"Title": "Power-law exponents by model and layer",
                "Subject": f"WeightWatcher • WWFit and Slope MP • {len(names)} checkpoints"}
    with PdfPages(args.output, metadata=metadata) as pdf:
        for i, (title, panels) in enumerate(sections(data, names), 1):
            fig = detail(title, panels, i + args.page_offset)
            pdf.savefig(fig)
            plt.close(fig)
            bookmarks.append([1, title, i])
    try:
        import fitz
    except ImportError:
        print("Install PyMuPDF for PDF bookmarks.")
    else:
        with fitz.open(args.output) as doc:
            doc.set_toc(bookmarks)
            doc.saveIncr()
    print(f"{len(names)} checkpoints, {len(bookmarks)} pages in {args.output}")


if __name__ == "__main__":
    main()
