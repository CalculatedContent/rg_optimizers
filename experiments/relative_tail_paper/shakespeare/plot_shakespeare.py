"""Make paper figures. All intervals come from individual training seeds."""
import re
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator, NullFormatter
import numpy as np
from reproduce import ARMS, FAMILIES

OUT=Path(__file__).resolve().parent/'figures'
plt.rcParams.update({'font.size':9, 'font.family':'DejaVu Sans', 'axes.spines.top':False,
                     'axes.spines.right':False,'axes.linewidth':.65,'axes.edgecolor':'#56636c',
                     'axes.labelcolor':'#1e2b36','axes.titlecolor':'#172e40',
                     'axes.titleweight':'bold','xtick.color':'#455662','ytick.color':'#455662',
                     'xtick.major.size':2.5,'ytick.major.size':2.5,'legend.frameon':False,
                     'pdf.fonttype':42, 'ps.fonttype':42, 'savefig.facecolor':'white'})
COLORS=dict(zip(ARMS,['#126784','#805796','#ad5a21']))
ALPHA_LABEL = r'Relative-tail mean layer exponent $\bar{\alpha}_{\rm w}$'
PPL_LABEL = 'Test perplexity per character'

def finish(fig, stem):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT/(stem+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(OUT/(stem+'.png'),dpi=210)
    plt.close(fig)

def formatk(x,_):
    return f'{x/1000:g}k'

def colorbar(fig,pts,rect,ticks):
    c=fig.colorbar(pts,cax=fig.add_axes(rect),orientation='horizontal',ticks=ticks)
    c.outline.set_visible(False)
    c.ax.xaxis.set_major_formatter(FuncFormatter(formatk))
    c.set_label('Training updates',labelpad=0)

def test_panel(ax, table, best, bars, norm):
    ax.set_axisbelow(True)
    ax.grid(axis='both', linewidth=.55, color='#dbe3e8')
    ax.axvline(2, color='#536b7c', linewidth=1.0, linestyle=(0, (3.5, 2.5)))
    ax.plot(table.alpha, table.test_ppl, linewidth=.8, color='#b4c2ca', zorder=1)
    palette = plt.get_cmap('viridis')
    for point in bars.itertuples():
        color = '#795434' if point.step == best.step else palette(norm(point.step))
        ax.errorbar(point.alpha, point.test_ppl, xerr=point.alpha_sem, yerr=point.test_ppl_sem,
                    fmt='none', ecolor=color, elinewidth=.85, capsize=2.5, capthick=.8, zorder=2)
    dots = ax.scatter(table.alpha, table.test_ppl, c=table.step, cmap=palette, norm=norm,
                      s=18, linewidths=.35, edgecolors='white', zorder=3)
    ax.scatter(best.alpha, best.test_ppl, marker='*', s=112, facecolor='#efa142',
               edgecolor='#68482c', linewidth=.85, zorder=4)
    ax.set_xlabel(ALPHA_LABEL, labelpad=3)
    ax.set_ylabel(PPL_LABEL, labelpad=4)
    return dots


def mark_minimum(ax, best, position, fontsize=8.1, align='left'):
    label = (f'Minimum at {best.step/1000:g}k updates\n'
             + r'$\bar{\alpha}_{\rm w}$' + f' = {best.alpha:.3f} ± {best.alpha_sem:.3f}\n'
             + f'Perplexity = {best.test_ppl:.3f} ± {best.test_ppl_sem:.3f}')
    ax.annotate(label, xy=(best.alpha, best.test_ppl), xytext=position, textcoords='axes fraction',
                va='top', ha=align, fontsize=fontsize, color='#243d4e', linespacing=1.24, zorder=5,
                bbox=dict(boxstyle='round,pad=.30', facecolor='white', edgecolor='#cbd6df', linewidth=.65),
                arrowprops=dict(arrowstyle='-', linewidth=.85, color='#795434', shrinkA=0, shrinkB=7))


def main_sgdm(summary):
    cohort = summary.query('optimizer == "SGDM" and step >= 20000').sort_values('step')
    assert len(cohort) == 161 and (cohort[['alpha_n', 'test_ppl_n']] == 5).all().all()
    best = cohort.loc[cohort.test_ppl.idxmin()]
    bars = cohort[(cohort.step % 10000 == 0) | (cohort.step == best.step)]
    fig, ax = plt.subplots(figsize=(7.1, 3.75))
    fig.subplots_adjust(left=.11, right=.985, top=.90, bottom=.285)
    dots = test_panel(ax, cohort, best, bars, Normalize(20000, 100000))
    ax.set_title('Shakespeare GPT trained with SGDM', loc='left', fontsize=12, pad=8)
    ax.xaxis.set_major_locator(MultipleLocator(.1))
    ax.yaxis.set_major_locator(MultipleLocator(.1))
    ax.margins(x=.05, y=.075)
    mark_minimum(ax, best, (.095, .53))
    colorbar(fig, dots, [.315, .099, .40, .021], np.arange(20000, 100001, 20000))
    finish(fig, 'shakespeare_sgdm_relative_test')


def pilot_test(replay, arm):
    cohort = replay[(replay.optimizer == arm) & (replay.step >= 500)].sort_values('step')
    assert len(cohort) == 40 and (cohort[['alpha_n', 'test_ppl_n']] == 5).all().all()
    all_arms = replay[replay.step >= 500]
    minima = all_arms.loc[all_arms.groupby('optimizer').test_ppl.idxmin()]
    best = cohort.loc[cohort.test_ppl.idxmin()]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.75))
    fig.subplots_adjust(left=.087, right=.986, top=.81, bottom=.285, wspace=.26)
    fig.text(.087, .96, arm + ' pilot', va='top', fontsize=12, weight='bold', color='#172e40')
    for ax, start, title in zip(axes, (500, 10000), ('500–20,000 updates', '10,000–20,000 updates')):
        q = cohort[cohort.step >= start]
        bars = q[(q.step % 2500 == 0) | (q.step == best.step) | (q.step == start)]
        dots = test_panel(ax, q, best, bars, Normalize(500, 20000))
        ax.set_title(title, loc='left', fontsize=9.25, pad=4)
        # The two pilot files use the same limits for each training window.
        ref = all_arms[all_arms.step >= start]
        ref_bars = ref[(ref.step % 2500 == 0) | (ref.step == start) | (ref.step.isin(minima.step))]
        for name, set_limits in [('alpha', ax.set_xlim), ('test_ppl', ax.set_ylim)]:
            low = min(ref[name].min(), (ref_bars[name] - ref_bars[name + '_sem']).min())
            high = max(ref[name].max(), (ref_bars[name] + ref_bars[name + '_sem']).max())
            if name == 'alpha':
                low, high = min(low, 2), max(high, 2)
            pad = .065 * (high - low)
            set_limits(low - pad, high + pad)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
    axes[1].set_ylabel('')
    for ax in axes:
        ax.set_xlabel('')
    fig.text(.54, .195, ALPHA_LABEL, va='center', ha='center', color='#1e2b36')
    mark_minimum(axes[1], best, (.985, .95), fontsize=7.25, align='right')
    colorbar(fig, dots, [.315, .099, .40, .021], [500, 5000, 10000, 15000, 20000])
    finish(fig, 'shakespeare_' + arm.lower().replace(' ', '_') + '_relative_test')


def early_trajectories(table):
    fig,axs=plt.subplots(3,2,figsize=(7.1,5.95),sharex=True,sharey='col')
    fig.subplots_adjust(left=.109,right=.984,top=.944,bottom=.085,wspace=.29,hspace=.42)
    for row,arm in enumerate(ARMS):
        q=table[(table.optimizer==arm)&(table.step.between(500,20000))]
        for col,metric in enumerate(('alpha','validation_ppl')):
            ax=axs[row,col]
            if metric=='alpha':ax.axhline(2,lw=.85,ls='--',color='#687b86')
            ax.grid(axis='y',color='#dee4e6',lw=.55)
            ax.fill_between(q.step,q[metric]-q[metric+'_sem'],q[metric]+q[metric+'_sem'],color=COLORS[arm],alpha=.18,lw=0)
            ax.plot(q.step,q[metric],color=COLORS[arm],lw=1.1)
            if row==0:ax.set_title('Average layer exponent' if col==0 else 'Validation perplexity',loc='left',size=10)
            ax.set_ylabel(r'$\bar{\alpha}$' if col==0 else 'Perplexity')
            if col==0:ax.text(.03,.94,arm,va='top',transform=ax.transAxes,size=8,color=COLORS[arm],weight='bold')
            ax.set_xticks([2000,5000,10000,15000,20000])
            ax.xaxis.set_major_formatter(FuncFormatter(formatk))
            if row==2:ax.set_xlabel('Training updates',labelpad=2)
    finish(fig,'shakespeare_validation_20k')

def family_fig(table):
    fig,axs=plt.subplots(3,2,figsize=(7.1,5.58),sharex=True,sharey=True)
    fig.subplots_adjust(left=.172,right=.985,top=.935,bottom=.1,wspace=.11,hspace=.44)
    for row, arm in enumerate(ARMS):
        for col,step in enumerate((2000,20000)):
            ax=axs[row,col]
            q=table[(table.optimizer==arm)&(table.step==step)].set_index('family').loc[FAMILIES]
            ax.grid(axis='y',color='#e7ebed',lw=.52)
            ax.axvline(2,color='#6c7d87',lw=.85,ls='--')
            ax.errorbar(q.alpha,-np.arange(len(q)),xerr=q.alpha_sem,fmt='o',markersize=3.5,
                        elinewidth=.85,capsize=2,color=COLORS[arm])
            ax.set_yticks(-np.arange(len(q)),FAMILIES,fontsize=8)
            ax.set_title(f'{arm} · {step//1000}k updates',size=8.5,loc='left')
            if row==2:ax.set_xlabel(r'Family average $\bar{\alpha}$')
    finish(fig,'shakespeare_family_budgets')

def layer_fig(fits,table):
    q=table.query('optimizer=="SGDM" and step==20000').set_index('layer')
    obs=fits.query('optimizer=="SGDM" and step==20000')
    names=['transformer.wte.weight','transformer.wpe.weight']
    names+=sorted(set(obs.layer)-set(names))
    short=['Token / output','Position']
    for name in names[2:]:
        m=re.search(r'\.h\.(\d)\.(.+)\.weight$',name)
        short.append(f'B{int(m.group(1))+1} '+{'attn.c_attn':'QKV','attn.c_proj':'attn output',
                    'mlp.c_fc':'MLP in','mlp.c_proj':'MLP out'}[m.group(2)])
    q=q.loc[names]; ys=np.arange(len(names))[::-1]
    fig,ax=plt.subplots(figsize=(4.3,4.05))
    fig.subplots_adjust(left=.24,right=.98,top=.906,bottom=.115)
    ax.set_title('SGDM at 20k updates',loc='left',size=10)
    ax.grid(axis='y',color='#e3e8ea',lw=.55)
    ax.axvline(2,color='#6c7d87',lw=.85,ls='--')
    ax.errorbar(q.alpha,ys,xerr=q.alpha_sem,fmt='D',markersize=3.4,color=COLORS['SGDM'],capsize=2,
                elinewidth=.85,label='Mean ± 1 SEM',zorder=3)
    obs=obs.assign(y=obs.layer.map(dict(zip(names,ys)))+ (obs.seed-1342)*.055)
    ax.scatter(obs.alpha,obs.y,marker='o',s=8,color='#879aa3',lw=.3,edgecolor='white',zorder=2,label='Individual seed')
    ax.set_yticks(ys,short,fontsize=7.3); ax.set_xscale('log'); ax.set_xticks([1.5,2,3,5,10,15],['1.5','2','3','5','10','15'])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r'Matrix exponent $\alpha_\ell$ (log scale)')
    ax.legend(loc='upper right',fontsize=6.5,handletextpad=.2)
    finish(fig,'shakespeare_layers_sgdm_20k')

def figures(summary,replay,families,layers,fits):
    main_sgdm(summary)
    for arm in ARMS[1:]:pilot_test(replay,arm)
    early_trajectories(summary)
    family_fig(families)
    layer_fig(fits,layers)
