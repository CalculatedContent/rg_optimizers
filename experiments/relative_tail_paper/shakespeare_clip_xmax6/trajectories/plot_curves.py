"""Plot Shakespeare test perplexity against the model exponent after finger clipping."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OPTIMIZERS = {'sgdm': 'SGD with momentum', 'native': 'Native AdamW', 'modified': 'Modified AdamW'}
RULES = {'alpha_all': ('all', 'Test every matrix for clipping'),
         'alpha_high': ('raw_over_6', 'Test only matrices with raw α > 6')}
SEEDS = set(range(1340, 1345))
MINIMUM_STEPS = {'sgdm': 33000, 'native': 20000, 'modified': 20000}
INK = '#173445'
TEXT = '#395766'
SUBTLE = '#acbcc2'
ORANGE = '#ed8841'
COLORS = LinearSegmentedColormap.from_list('updates', ['#4c2871', '#365a90', '#168780', '#75ae42', '#dfba28'])
UPDATE_NORM = Normalize(20000, 100000)


def measure(path):
    observations = pd.read_csv(path)
    keys = ['arm', 'seed', 'step']
    if {'mode', 'alpha', 'test_ppl'}.issubset(observations.columns) and 'alpha_all' not in observations:
        fit_names = {'strict_six':'alpha_all', 'only_raw_alpha_over_6':'alpha_high'}
        fitted = observations[observations['mode'].isin(fit_names)].copy()
        if (fitted.duplicated([*keys, 'mode']).any()
                or fitted.groupby(keys).test_ppl.nunique().ne(1).any()):
            raise ValueError('Clipping modes must refer to the same seed checkpoint and test score')
        paired = fitted.pivot(index=keys, columns='mode', values='alpha').rename(columns=fit_names)
        observations = paired.join(fitted.groupby(keys).test_ppl.first()).reset_index()
    required = [*keys, 'test_ppl', *RULES]
    if not set(required).issubset(observations.columns):
        raise ValueError(f'Seed table must include {required}')
    if (set(observations.arm) != set(OPTIMIZERS) or observations.duplicated(keys).any()
            or not np.isfinite(observations[required[1:]].to_numpy()).all()
            or not observations.step.between(20000, 100000).all()):
        raise ValueError('Unexpected optimizers, repeated checkpoints or invalid measurements')
    groups = observations.groupby(['arm', 'step'], sort=True)
    if not groups.seed.apply(lambda values: set(values) == SEEDS).all():
        raise ValueError('Every point requires the same five observed seeds in both coordinates')
    stats = groups.agg(ppl=('test_ppl', 'mean'), ppl_se=('test_ppl','sem'),
                       alpha_all=('alpha_all','mean'), alpha_all_se=('alpha_all','sem'),
                       alpha_high=('alpha_high','mean'), alpha_high_se=('alpha_high','sem')).reset_index()
    for arm, known_minimum in MINIMUM_STEPS.items():
        q = stats.loc[stats.arm == arm]
        if not {20000, known_minimum, 100000}.issubset(q.step):
            raise ValueError(f'{arm} is missing an endpoint or the minimum checkpoint')
        if int(q.loc[q.ppl.idxmin(), 'step']) != known_minimum:
            raise ValueError(f'{arm} disagrees with the test-perplexity minimum on the common 20k–100k window')
    return stats


def axis_limits(q):
    low = min(2., min((q[key] - q[key+'_se']).min() for key in RULES))
    high = max(2., max((q[key] + q[key+'_se']).max() for key in RULES))
    left_pad = max(.025, .085 * (high - low))
    bottom = (q.ppl - q.ppl_se).min()
    top = (q.ppl + q.ppl_se).max()
    vertical_pad = max(.03, .13 * (top - bottom))
    return [(low-left_pad, high+left_pad), (bottom-vertical_pad, top+vertical_pad)]


def step_label(step):
    return f'{step / 1000:g}k'


def annotate_steps(ax, q, key, min_step):
    """Place a few update labels in screen space, away from nearby points and the plot edges."""
    chosen = ([min_step, 100000, 20000, 60000] if len(q) > 7
              else [min_step, 100000, *q.step.to_list()])
    labeled = set()
    boxes = []
    point_positions = ax.transData.transform(q[[key,'ppl']].to_numpy())
    x0, y0, x1, y1 = ax.get_window_extent().extents
    dpi_scale = ax.figure.dpi / 72
    fs = 8.2
    for step in chosen:
        if step in labeled or step not in set(q.step):
            continue
        labeled.add(step)
        row = q.loc[q.step == step].iloc[0]
        px, py = ax.transData.transform((row[key], row.ppl))
        s = step_label(step)
        w = (.66 * len(s) * fs + 1) * dpi_scale
        h = (fs + 2.) * dpi_scale
        candidates = [(6,7), (6,-12), (-6,7), (-6,-12), (0,12), (0,-17),
                      (12,1), (-12,1), (0,20), (0,-24)]
        scored = []
        for dx,dy in candidates:
            ha = 'left' if dx > 0 else 'right' if dx < 0 else 'center'
            lx = px + dx*dpi_scale - (w if ha == 'right' else w/2 if ha == 'center' else 0)
            ly = py + dy*dpi_scale
            box = (lx-1, ly-1, lx+w+1, ly+h+1)
            beyond = max(x0-box[0],0)+max(y0-box[1],0)+max(box[2]-x1,0)+max(box[3]-y1,0)
            overlaps = sum(max(min(box[2],b[2])-max(box[0],b[0]),0) *
                           max(min(box[3],b[3])-max(box[1],b[1]),0) for b in boxes)
            near = ((point_positions[:,0] >= box[0]-3) & (point_positions[:,0] <= box[2]+3) &
                    (point_positions[:,1] >= box[1]-3) & (point_positions[:,1] <= box[3]+3)).sum()
            score = 1000*beyond + 30*overlaps + 150*near + abs(dx)*.02 + abs(dy)*.025
            scored.append((score, dx, dy, ha, box))
        _,dx,dy,ha,box = min(scored, key=lambda item: item[0])
        boxes.append(box)
        ax.annotate(s, (row[key],row.ppl), xytext=(dx,dy), textcoords='offset points',
                    ha=ha, va='bottom', fontsize=fs, color=INK, zorder=7,
                    bbox=dict(boxstyle='round,pad=.08', facecolor='white', edgecolor='none', alpha=.83))


def panel(ax, q, key, limits):
    min_row = q.loc[q.ppl.idxmin()]
    ax.set(xlim=limits[0], ylim=limits[1])
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#d7e1e5', lw=.7)
    ax.axvline(2, color='#718692', ls=(0,(4,3)), lw=.9, zorder=1)
    ax.plot(q[key], q.ppl, color=SUBTLE, lw=1.1 if len(q)<25 else .85, zorder=1)
    show = q if len(q)<=20 else q.loc[(q.step % 10000 == 0) | (q.step == min_row.step)]
    for _, row in show.iterrows():
        color = COLORS(UPDATE_NORM(row.step))
        ax.errorbar(row[key], row.ppl, xerr=row[key+'_se'], yerr=row.ppl_se,
                    fmt='none', ecolor=color, elinewidth=.95, capsize=2.4, capthick=.85, zorder=2)
    ax.scatter(q[key], q.ppl, c=q.step, cmap=COLORS, norm=UPDATE_NORM,
               edgecolor='white', linewidth=.55, s=36 if len(q)<25 else 17, zorder=4)
    ax.scatter(min_row[key], min_row.ppl, s=119, marker='*', facecolor=ORANGE,
               edgecolor='#754422', linewidth=.9, zorder=5)
    ax.set_xlabel('Relative-tail weighted mean α', labelpad=4)
    ax.set_ylabel('Test perplexity', labelpad=4)
    ax.tick_params(axis='both', length=3, labelsize=9.3, pad=2)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    for axis in [ax.yaxis,ax.xaxis]:
        formatter=ScalarFormatter(useOffset=False)
        formatter.set_scientific(False)
        axis.set_major_formatter(formatter)
    annotate_steps(ax, q, key, int(min_row.step))


def colorbar(fig, box, side_label=False):
    ticks = np.arange(20000,100001,20000)
    ax = fig.add_axes(box)
    sm = plt.cm.ScalarMappable(norm=UPDATE_NORM, cmap=COLORS)
    bar=fig.colorbar(sm,cax=ax,orientation='horizontal',ticks=ticks)
    bar.ax.set_xticklabels([step_label(s) for s in ticks])
    bar.ax.tick_params(length=0, pad=2, labelsize=8.2, colors=TEXT)
    bar.outline.set_visible(False)
    if side_label:
        fig.text(box[0]-.014,box[1]+box[3]/2,'Training updates',ha='right',va='center',color=TEXT,fontsize=8.35)
    else:
        ax.set_title('Training updates', loc='center', color=TEXT, fontsize=8.8, pad=3)


def minimum_text(q,key):
    m=q.loc[q.ppl.idxmin()]
    return (f'Minimum at {step_label(m.step)}: PPL {m.ppl:.3f} ± {m.ppl_se:.3f}   ·   '
            f'α {m[key]:.3f} ± {m[key+"_se"]:.3f}')


def footnote(fig,arm,npoints):
    dense = npoints > 20
    grid = 'Bars at 10k intervals and the minimum.' if dense else 'Bars at every checkpoint.'
    fig.text(.080,.070, f'{npoints} checkpoints · Five-seed means · Dashed line at α = 2.', color=TEXT, fontsize=8.4)
    fig.text(.080,.045, f'{grid} Both axes show ±1 standard error.', color=TEXT, fontsize=8.05)
    if arm == 'sgdm':
        fig.text(.080,.020,'The 33k spectra come from a validated checkpoint replay.',color=TEXT,fontsize=8.05)


def header(fig,q,pdf=False):
    name=OPTIMIZERS[q.arm.iat[0]]
    top=.963 if pdf else .955
    fig.text(.077,top,'Tiny Shakespeare GPT  ·  20k–100k updates',color=TEXT,fontsize=10.2,va='top')
    fig.text(.075,top-(.033 if pdf else .052),name,color=INK,fontsize=19.0,weight='bold',va='top')
    fig.text(.077,top-(.077 if pdf else .125),'Test perplexity vs. average α',color=INK,fontsize=14.0,va='top')


def draw_single(q,key,lims):
    fig=plt.figure(figsize=(5.15,5.72))
    header(fig,q)
    fig.text(.077,.754,RULES[key][1],color=INK,fontsize=12.1,weight='bold')
    fig.text(.077,.709,minimum_text(q,key),color=TEXT,fontsize=9.15)
    ax=fig.add_axes([.164,.285,.762,.382])
    panel(ax,q,key,lims)
    colorbar(fig,[.33,.145,.40,.018])
    footnote(fig,q.arm.iat[0],len(q))
    return fig


def draw_page(q,lims):
    fig=plt.figure(figsize=(5.15,8.93))
    header(fig,q,pdf=True)
    for (key,(_suffix,title)), baseline in zip(RULES.items(), [.732,.354]):
        fig.text(.078,baseline+.081,title,color=INK,fontsize=12.0,weight='bold')
        fig.text(.078,baseline+.050,minimum_text(q,key),color=TEXT,fontsize=8.7)
        ax=fig.add_axes([.164,baseline-.205,.762,.228])
        panel(ax,q,key,lims)
    colorbar(fig,[.36,.081,.48,.011],side_label=True)
    # A shared note leaves room for the two plotting scales.
    arm=q.arm.iat[0]
    note=(f'{len(q)} checkpoints · Five seeds · Both axes show ±1 SE · Dashed line at α = 2.')

    fig.text(.078,.044,note,color=TEXT,fontsize=7.8,wrap=True)
    if arm=='sgdm':
        fig.text(.078,.024,'The 33k spectra come from a validated checkpoint replay.',color=TEXT,fontsize=7.8)
    return fig


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--input', type=Path, default=HERE/'seed_curves.csv')
    cli.add_argument('--output', type=Path, default=HERE)
    args=cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    summary=measure(args.input)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a1b5be',
                         'axes.linewidth':.8,'axes.labelcolor':INK,'text.color':INK,
                         'xtick.color':TEXT,'ytick.color':TEXT,'savefig.facecolor':'white'})
    filename=args.output/'Shakespeare_perplexity_vs_clipped_alpha.pdf'
    metadata={'Title':'Shakespeare test perplexity versus clipped average layer exponent',
              'CreationDate':None,'ModDate':None}
    with PdfPages(filename,metadata=metadata) as pdf:
        for arm in OPTIMIZERS:
            q=summary.loc[summary.arm==arm].sort_values('step')
            lims=axis_limits(q)
            for key,(suffix,_) in RULES.items():
                fig=draw_single(q,key,lims)
                fig.savefig(args.output/f'Shakespeare_{arm}_perplexity_vs_clipped_alpha_{suffix}.png',dpi=210)
                plt.close(fig)
            fig=draw_page(q,lims)
            pdf.savefig(fig)
            plt.close(fig)


if __name__=='__main__':
    main()
