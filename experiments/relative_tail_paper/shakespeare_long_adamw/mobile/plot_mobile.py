"""Render six mobile PNGs and one two-panel vector PDF per optimizer.

Usage from this directory: python plot_mobile.py
Dependencies: numpy, pandas, matplotlib.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NAMES = {'sgdm': 'SGD with momentum', 'native': 'Native AdamW', 'modified': 'Modified AdamW'}
STEMS = {'sgdm': 'SGDM', 'native': 'Native_AdamW', 'modified': 'Modified_AdamW'}
STEPS = np.arange(20_000, 100_001, 500)
CMAP = plt.get_cmap('viridis')
NORM = Normalize(20_000, 100_000)
INK = '#19364a'
MUTED = '#3c5667'
LINE = '#20627b'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10.5,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#a2b3bc', 'axes.linewidth': 0.8,
                     'pdf.fonttype': 42, 'savefig.facecolor': 'white'})

def measure(path):
    rows = pd.read_csv(path)
    assert set(rows.arm) == set(NAMES)
    for _, data in rows.groupby(['arm','seed']):
        np.testing.assert_array_equal(np.sort(data.step), STEPS)
    assert all(set(x.seed) == set(range(1340,1345)) for _, x in rows.groupby('arm'))
    np.testing.assert_allclose(rows.test_ppl, np.exp(rows.test_loss), rtol=2e-10)
    return rows.groupby(['arm','step']).agg(alpha=('alpha','mean'), aerr=('alpha','sem'),
                                           ppl=('test_ppl','mean'), perr=('test_ppl','sem')).reset_index()

def draw(fig, box, arm, kind, data):
    x0,y0,w,h = box
    def write(x,y,s,**opts):
        fig.text(x0+x*w,y0+y*h,s,**opts)
    def axes(x,y,ww,hh):
        return fig.add_axes([x0+x*w,y0+y*h,ww*w,hh*h])
    q = data[data.arm == arm]
    best = q.loc[q.ppl.idxmin()]
    write(.075,.942,'Tiny Shakespeare  /  '+NAMES[arm],fontsize=10,color=MUTED,va='top')
    xlabel = 'average α' if kind == 'alpha' else 'training step'
    write(.072,.871,'Test perplexity vs. '+xlabel,fontsize=16.2,weight='bold',color=INK,va='top')
    ax = axes(.162,.232,.797,.474)
    ax.grid(axis='y', color='#dde5e9', linewidth=.75)
    ax.set_axisbelow(True)
    ax.set_ylabel('Test perplexity', labelpad=5)
    ax.tick_params(length=3,width=.75)
    x = q.alpha if kind == 'alpha' else q.step/1000
    marks = q[(q.step % 10000 == 0) | (q.step == best.step)]
    selected_x = marks.alpha if kind == 'alpha' else marks.step/1000
    if kind == 'alpha':
        ax.axvline(2, color='#697e8b',lw=1.2,ls=(0,(4,3)),zorder=1)
        ax.plot(x,q.ppl,lw=.85,color='#a5b7bf',zorder=1)
        ax.scatter(x,q.ppl,c=q.step,cmap=CMAP,norm=NORM,s=13,
                   edgecolor='white',linewidth=.28,zorder=3)
        ax.set_xlim((1.77,2.36) if arm=='sgdm' else (1.93,3.10))
        ax.xaxis.set_major_locator(MultipleLocator(.1 if arm=='sgdm' else .2))
        ax.set_xlabel('Relative-tail weighted mean α',labelpad=4)
        bar=fig.colorbar(ScalarMappable(norm=NORM,cmap=CMAP),
                         cax=axes(.30,.087,.57,.021),orientation='horizontal',
                         ticks=[20000,40000,60000,80000,100000])
        bar.ax.set_xticklabels(['20k','40k','60k','80k','100k'])
        bar.ax.tick_params(length=0,pad=2,labelsize=8.2)
        bar.outline.set_visible(False)
        write(.162,.096,'Step',color=MUTED,fontsize=8.7,va='center')
    else:
        ax.fill_between(x,q.ppl-q.perr,q.ppl+q.perr,color='#acd7dd',alpha=.54,linewidth=0)
        ax.plot(x,q.ppl,color=LINE,lw=1.6,zorder=2)
        ax.set_xlim(17.5,102.5)
        ax.set_xticks([20,40,60,80,100],labels=['20k','40k','60k','80k','100k'])
        ax.set_xlabel('Training updates',labelpad=4)
        write(.162,.078,'Band shows ±1 standard error across five seeds.',
              fontsize=8.7,color=MUTED,va='center')
    ax.errorbar(selected_x,marks.ppl,xerr=marks.aerr if kind=='alpha' else None,
                yerr=marks.perr,fmt='none',ecolor='#516c79',alpha=.86,
                elinewidth=.8,capsize=2,zorder=2)
    ax.set_ylim((5.31,5.89) if arm=='sgdm' else (4.95,6.67))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.scatter(best.alpha if kind=='alpha' else best.step/1000,best.ppl,
               marker='*',s=122,facecolor='#ffa44d',edgecolor='#603d21',lw=.95,zorder=4)
    if kind=='alpha':
        subtitle=f'Lowest mean in window: {best.ppl:.3f} at α = {best.alpha:.3f}'
    else:
        subtitle=f'Lowest mean in window: {best.ppl:.3f} at {best.step/1000:g}k updates'
    write(.075,.765,subtitle,fontsize=9.2,color=MUTED,va='top')
    if kind=='alpha':
        write(.162,.013,'Bars show ±1 standard error across five seeds.',fontsize=8.7,
              color=MUTED,va='center')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=HERE.parent/'results/seed_trajectories.csv')
    parser.add_argument('--output',type=Path,default=HERE)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    data=measure(args.input)
    for arm, name in NAMES.items():
        stem='Shakespeare_'+STEMS[arm]
        for kind in ['alpha','step']:
            fig=plt.figure(figsize=(4.75,3.62))
            draw(fig,(0,.018,1,.98),arm,kind,data)
            fig.savefig(args.output/f'{stem}_perplexity_vs_{kind}.png',dpi=220)
            plt.close(fig)
        fig=plt.figure(figsize=(4.75,7.63))
        draw(fig,(0,.531,1,.464),arm,'alpha',data)
        draw(fig,(0,.034,1,.464),arm,'step',data)
        fig.add_artist(plt.Line2D([.075,.96],[.502,.502],transform=fig.transFigure,
                                  lw=.75,color='#d9e1e5'))
        fig.savefig(args.output/f'{stem}_perplexity.pdf',
                    metadata={'Title':f'Tiny Shakespeare | {name} | Test perplexity',
                              'CreationDate':None,'ModDate':None})
        plt.close(fig)

if __name__=='__main__':
    main()
