"""Plot the matched Tiny Shakespeare SGDM test trajectories from 20k through 100k."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

HERE = Path(__file__).resolve().parent
KEY = ['seed', 'step']
STEPS = np.arange(20_000,100_001,500)
SEEDS = set(range(1340,1345))
FIELDS = ['alpha','test_perplexity','test_accuracy','sampled_train_ce']
INK = '#213844'
C_MAP = LinearSegmentedColormap.from_list('training',plt.get_cmap('viridis')(np.linspace(.08,.88,200)))
NORM = Normalize(STEPS[0],STEPS[-1])
MEASURES = {
    'test_perplexity': ('Test perplexity','Minimum at 33k',5.31,5.88,[5.4,5.5,5.6,5.7,5.8]),
    'test_accuracy': ('Test accuracy (%)','Maximum at 97.5k',51.0,52.94,[51.0,51.5,52.0,52.5]),
}

def score(data):
    f = pd.read_csv(data/'layer_fits.csv.gz')
    e = pd.read_csv(data/'evaluations.csv.gz')
    assert set(e.seed) == SEEDS and (e.groupby('seed').size() == len(STEPS)).all()
    assert not e.duplicated(KEY).any() and not f.duplicated(KEY+['matrix']).any()
    assert set(e.step) == set(STEPS) and (f.groupby(KEY).size() == 18).all()
    assert (e.test_targets == 55769).all() and (e.train_targets == 15360).all()
    assert (f.k.between(1,f.N) & (f.D >= 0)).all()
    f['w'] = (f.k / f.N) / (f.D + .02)
    f['weighted'] = f.w * f.alpha
    model = f.groupby(KEY)[['weighted','w']].sum()
    model['alpha'] = model.weighted / model.w
    obs = e.merge(model.alpha.rename('alpha').reset_index(),on=KEY,validate='one_to_one')
    obs['test_perplexity'] = np.exp(obs.test_ce)
    means = obs.groupby('step')[FIELDS].mean().join(obs.groupby('step')[FIELDS].sem().add_suffix('_sem'))
    assert means.test_perplexity.idxmin() == 33000 and means.test_accuracy.idxmax() == 97500
    return obs, means

def draw_panel(ax, means, metric):
    label, annotation, low, high, ticks = MEASURES[metric]
    optimum = means[metric].idxmin() if metric=='test_perplexity' else means[metric].idxmax()
    ax.grid(axis='y',color='#d8e0e5',lw=.55)
    ax.set_axisbelow(True)
    ax.axvline(2,color='#7a8e99',lw=.8,ls=(0,(3,3)),zorder=0)
    ax.plot(means.alpha,means[metric],color='#aab9c1',lw=.65,zorder=1)
    for step in sorted({*STEPS[::20],optimum}):
        pt=means.loc[step]
        ax.errorbar(pt.alpha,pt[metric],xerr=pt.alpha_sem,yerr=pt[metric+'_sem'],
                    color=C_MAP(NORM(step)),lw=.65,elinewidth=.65,capsize=1.7,alpha=.9,zorder=2)
    ax.scatter(means.alpha,means[metric],c=means.index,cmap=C_MAP,norm=NORM,s=9.5,
               linewidths=.23,edgecolors='white',zorder=3)
    pt = means.loc[optimum]
    ax.scatter(pt.alpha,pt[metric],marker='*',s=64,c='#f4a64a',edgecolors='#634322',
               linewidths=.75,zorder=4)
    label_pos = (.05,.48) if metric=='test_perplexity' else (.13,.88)
    ax.annotate(annotation,(pt.alpha,pt[metric]),xytext=label_pos,textcoords='axes fraction',
                fontsize=7.35,ha='left',va='center',color=INK,
                arrowprops={'arrowstyle':'-','color':'#7d6148','lw':.7,'shrinkA':2,'shrinkB':4},
                bbox={'facecolor':'white','edgecolor':'none','alpha':.92,'pad':.8},zorder=5)
    ax.set_xlim(1.79,2.33)
    ax.set_xticks([1.8,1.9,2.0,2.1,2.2,2.3]); ax.set_ylim(low,high); ax.set_yticks(ticks)
    ax.set_title(label,pad=3,loc='left',fontsize=10,fontweight='bold',color=INK)
    ax.set_xlabel(r'Relative-tail weighted mean $\bar{\alpha}_{\rm w}$',fontsize=8.2,labelpad=1)
    ax.tick_params(length=2.2,pad=2,width=.6,labelsize=7.2)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_color('#81919d')

def plot(means, metrics, output):
    combined = len(metrics)==2
    fig,axes = plt.subplots(1,len(metrics),figsize=(7.0 if combined else 3.45,2.05),squeeze=False)
    fig.subplots_adjust(left=.065 if combined else .12,right=.99,bottom=.30,top=.90,wspace=.21)
    for ax,metric in zip(axes[0],metrics): draw_panel(ax,means,metric)
    cax=fig.add_axes([.405 if combined else .41,.092,.35 if combined else .53,.030])
    cb=fig.colorbar(ScalarMappable(norm=NORM,cmap=C_MAP),cax=cax,orientation='horizontal')
    cb.outline.set_visible(False); cb.set_ticks([20000,40000,60000,80000,100000],labels=['20k','40k','60k','80k','100k'])
    cb.ax.tick_params(width=.5,length=1.8,pad=1.4,labelsize=6.6)
    fig.text(.39 if combined else .38,.1,'Training updates',fontsize=7.0,ha='right',va='center',color=INK)
    fig.savefig(output,metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)

def main(data, output):
    output.mkdir(parents=True,exist_ok=True)
    obs,means=score(data)
    obs.sort_values(KEY).to_csv(output/'late_per_seed.csv',index=False,float_format='%.12g')
    means.to_csv(output/'late_by_step.csv',float_format='%.12g')
    changes=[]
    for end in (97500,100000):
        paired=obs.set_index(['step','seed'])[FIELDS]
        change=paired.loc[end]-paired.loc[33000]
        changes.append(change.assign(start=33000,end=end))
    pd.concat(changes).to_csv(output/'late_paired_changes.csv',float_format='%.12g')
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'mathtext.fontset':'dejavusans',
                         'axes.labelcolor':INK,'axes.linewidth':.65,'xtick.color':INK,'ytick.color':INK})
    plot(means,list(MEASURES),output/'late_test_trajectory.pdf')
    for metric in MEASURES: plot(means,[metric],output/f'late_{metric}.pdf')
    print(means.loc[[20000,33000,97500,100000]].to_string())

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path,default=HERE/'data')
    cli.add_argument('--output',type=Path,default=HERE)
    args=cli.parse_args(); main(args.data,args.output)
