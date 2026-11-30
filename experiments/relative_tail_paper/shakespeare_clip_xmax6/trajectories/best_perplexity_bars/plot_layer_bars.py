"""Plot paired raw and finger-clipped layer fits at minimum test perplexity."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
import numpy as np
import pandas as pd


ARMS = {
    "sgdm": ("SGD with momentum", 33000),
    "native": ("AdamW", 20000),
    "modified": ("Modified AdamW", 20000),
}
MODES = {"off": ("Raw fit", "#7b96ae"), "strict_six": ("Clipping enabled", "#178379")}
BLOCK_NAMES = {
    "attn.c_attn": "Attention QKV",
    "attn.c_proj": "Attention output",
    "mlp.c_fc": "MLP expansion",
    "mlp.c_proj": "MLP projection",
}
INK = "#17364a"
TEXT = "#405c6c"


def matrix_rows():
    """Assign each unique matrix a bar row and a model-order group heading."""
    groups = [("Embeddings", [
        ("transformer.wte.weight", "Token / output"),
        ("transformer.wpe.weight", "Position"),
    ])]
    for block in range(4):
        groups.append((f"Block {block + 1}", [
            (f"transformer.h.{block}.{code}.weight", name)
            for code, name in BLOCK_NAMES.items()
        ]))
    matrices = []
    headings = []
    y = 0
    for group, members in groups:
        headings.append((y, group))
        for layer_id, label in members:
            y += 1
            matrices.append((y, layer_id, label))
        y += 1.3
    return matrices, headings


def summarize(source, matrices):
    observations = pd.read_csv(source)
    observations = observations.loc[observations.step.eq(
        observations.arm.map({key: step for key, (_, step) in ARMS.items()}))]
    keys = ["arm", "seed", "layer", "mode"]
    expected = pd.MultiIndex.from_product([
        ARMS, range(1340, 1345), [layer for _, layer, _ in matrices], MODES
    ], names=keys)
    observed = pd.MultiIndex.from_frame(observations[keys])
    if (observed.has_duplicates or len(expected.difference(observed))
            or len(observed.difference(expected))):
        raise ValueError("Expected 18 matched matrix fits in both modes for all five seeds per optimizer")
    if (not observations.status.eq("success").all()
            or not np.isfinite(observations[["alpha","D"]]).all().all()
            or not observations.D.between(0, 1).all()
            or not observations.actual_removed.between(0, 6).all()
            or not observations.loc[observations["mode"].eq("off"), "actual_removed"].eq(0).all()):
        raise ValueError("Invalid fit results")
    grouped = observations.groupby(["arm", "layer", "mode"])
    return grouped.agg(alpha=("alpha","mean"), alpha_se=("alpha","sem"),
                       D=("D","mean"), D_se=("D","sem"))


def draw(arm, table, matrices, headings, limits):
    name, step = ARMS[arm]
    fig = plt.figure(figsize=(6.22, 9.4))
    fig.text(.047,.967,"Tiny Shakespeare GPT",fontsize=10.3,color=TEXT,va="top")
    fig.text(.045,.938,name,fontsize=21.3,color=INK,weight="bold",va="top")
    fig.text(.047,.891,"Layer fits at minimum test perplexity",fontsize=14.1,color=INK,va="top")
    fig.text(.047,.855,f"{step:,} updates   ·   Search window 20k–100k",fontsize=10,color=TEXT,va="top")
    for i, (_, (label, col)) in enumerate(MODES.items()):
        left = [.048,.275][i]
        fig.add_artist(Rectangle((left,.809),.032,.010,facecolor=col,transform=fig.transFigure,
                                 edgecolor="none"))
        fig.text(left+.042,.814,label,fontsize=10,color=TEXT,va="center")
    ylim = (matrices[-1][0]+.72, -.58)
    label_width=.245
    first=.047
    panel_width=.300
    gap=.082
    left1 = first + label_width
    left2 = left1 + panel_width + gap
    fig.text(left1,.774,"Layer exponent α",color=INK,weight="bold",fontsize=10.9)
    fig.text(left2,.774,"KS distance D",color=INK,weight="bold",fontsize=10.9)
    grid_bottom, grid_height = .143, .611
    labels = fig.add_axes([first,grid_bottom,label_width-.005,grid_height])
    labels.set(xlim=(0,1),ylim=ylim)
    labels.set_axis_off()
    for y, title in headings:
        labels.text(0,y,title,weight="bold",fontsize=9.0,color=INK,va="center")
    for y,_,label in matrices:
        labels.text(.040,y,label,fontsize=9.0,color=TEXT,va="center")
    for field, left, major in [("alpha",left1,2), ("D",left2,.05)]:
        ax = fig.add_axes([left,grid_bottom,panel_width,grid_height], ylim=ylim)
        ax.set_xlim(0,limits[field])
        ax.xaxis.set_major_locator(MultipleLocator(major))
        if field=="D":
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.tick_params(axis="x", length=3,pad=3,labelsize=9)
        ax.set_yticks([])
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e0e8ec",linewidth=.6)
        for heading_y,_ in headings[1:]:
            ax.axhline(heading_y-.28,color="#e0e8ec",lw=.6,zorder=0)
        if field=="alpha":
            ax.axvline(2,color="#66808b",ls=(0,(3,3)),lw=.95,zorder=1)
        for i,(mode,(_,color)) in enumerate(MODES.items()):
            rows = table.loc[arm].xs(mode,level="mode").reindex(
                [layer for _,layer,_ in matrices])
            ypos = np.array([y for y,_,_ in matrices]) + [-.193,.193][i]
            ax.barh(ypos,rows[field],height=.294,color=color,linewidth=0,zorder=2)
            ax.errorbar(rows[field],ypos,xerr=rows[field+"_se"],fmt="none",
                        ecolor=INK,elinewidth=.85,capthick=.8,capsize=1.5,zorder=4)
    fig.text(.047,.085,"Bars show five-seed means. Whiskers span ±1 standard error.",color=TEXT,fontsize=9.1)
    fig.text(.047,.062,"Clipping tests every matrix and can remove up to six eigenvalues.",color=TEXT,fontsize=9.1)
    fig.text(.047,.039,"The dashed line marks α = 2. A smaller KS distance means a closer fit.",color=TEXT,fontsize=8.7)
    if arm=="sgdm":
        fig.text(.047,.016,"The 33k spectra come from a validated checkpoint replay.",color=TEXT,fontsize=8.4)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("layer_fits.csv"))
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    matrices, headings = matrix_rows()
    summary = summarize(args.input, matrices)
    limits = {}
    for k,interval in [("alpha",1.),("D",.025)]:
        largest = (summary[k]+summary[k+"_se"]).max()
        limits[k] = np.ceil(largest*1.025/interval)*interval
    args.output.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({
        "font.family":"DejaVu Sans","font.size":10,"pdf.fonttype":42,
        "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
        "axes.edgecolor":"#acbdc6","axes.linewidth":.75,"xtick.color":TEXT,
    })
    pdf_path = args.output/"shakespeare_layer_bars.pdf"
    meta = {"Title":"Shakespeare layer fits at minimum test perplexity",
            "CreationDate":None,"ModDate":None}
    with PdfPages(pdf_path,metadata=meta) as pdf:
        for arm in ARMS:
            fig = draw(arm,summary,matrices,headings,limits)
            fig.savefig(args.output/f"shakespeare_{arm}_layer_bars.png",dpi=215)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
