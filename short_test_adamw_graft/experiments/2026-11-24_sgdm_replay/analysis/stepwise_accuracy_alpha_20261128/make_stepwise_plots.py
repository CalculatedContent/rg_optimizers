#!/usr/bin/env python3
"""Plot every recorded SGDM Shakespeare validation-accuracy/alpha observation.

Source CSV contains five seeds x 41 measurements, including initialization.
No training is performed, and validation accuracy is never relabeled as train.
"""
from pathlib import Path
import csv
import json
import math
import hashlib
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
BLUE, INK, ORANGE = "#18497A", "#243447", "#BA6126"
SEEDS = list(range(1340,1345))
STEPS = list(range(0,20001,500))
TARGETS, BATCH_TARGETS = 1003853, 768
TCRIT = float(t.ppf(.975, 4))


def load():
    with (ROOT/"sgdm_seed_measurements.csv").open() as file:
        rows = [{k: int(v) if k in ("seed","step") else float(v)
                 for k,v in row.items()} for row in csv.DictReader(file)]
    assert len(rows) == 205
    assert {(r['seed'],r['step']) for r in rows} == {(s,u) for s in SEEDS for u in STEPS}
    summaries=[]
    for step in STEPS:
        group=[r for r in rows if r['step']==step]
        out=dict(step=step, equivalent_epochs=step*BATCH_TARGETS/TARGETS, n_seeds=5)
        for key in ('alpha','validation_accuracy_percent'):
            x=np.array([r[key] for r in group])
            out[key+'_mean']=float(x.mean())
            out[key+'_sample_sd']=float(x.std(ddof=1))
            out[key+'_ci95_half']=float(TCRIT*x.std(ddof=1)/math.sqrt(5))
        summaries.append(out)
    return rows,summaries


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
                        'axes.labelsize':12,'text.color':INK,'axes.labelcolor':INK,
                        'xtick.color':INK,'ytick.color':INK,'axes.edgecolor':'#9BA8B4',
                        'axes.spines.top':False,'axes.spines.right':False,
                        'grid.color':'#E1E7ED','grid.linewidth':.65,
                        'savefig.facecolor':'white','pdf.fonttype':42})


def save(fig,name):
    for ext in ('png','pdf'):
        fig.savefig(ROOT/f'{name}.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)


def trajectory(summaries):
    fig,ax=plt.subplots(figsize=(9.3,6.7))
    fig.subplots_adjust(left=.105,right=.89,bottom=.20,top=.81)
    fig.text(.105,.965,'SHAKESPEARE GPT  ·  SGD WITH MOMENTUM',color=BLUE,weight='bold',fontsize=10)
    fig.text(.105,.914,r'Accuracy versus average $\bar\alpha$',weight='bold',fontsize=20)
    fig.text(.105,.867,'Recorded every 500 updates · five-seed means with 95% confidence intervals',fontsize=11,color='#586878')
    active=[r for r in summaries if r['step']>0]
    x=np.array([r['alpha_mean'] for r in active])
    y=np.array([r['validation_accuracy_percent_mean'] for r in active])
    steps=np.array([r['step'] for r in active])
    cmap=LinearSegmentedColormap.from_list('training_progress',['#18497A','#288E8D','#B35F24'])
    norm=Normalize(0,20000)
    ax.errorbar(x,y,xerr=[r['alpha_ci95_half'] for r in active],
                yerr=[r['validation_accuracy_percent_ci95_half'] for r in active],
                fmt='none',ecolor='#9BAAB9',elinewidth=.7,alpha=.50,zorder=1)
    points=np.column_stack([x,y]);segments=np.stack([points[:-1],points[1:]],axis=1)
    lc=LineCollection(segments,cmap=cmap,norm=norm,linewidth=1.8,zorder=2)
    lc.set_array((steps[:-1]+steps[1:])/2);ax.add_collection(lc)
    dots=ax.scatter(x,y,c=steps,cmap=cmap,norm=norm,s=29,edgecolors='white',linewidth=.35,zorder=3)
    ax.axvline(2,color='#798895',ls=(0,(5,4)),lw=1.0,zorder=0)
    ax.set(xlim=(1.80,3.13),ylim=(26.5,56.7),
           xlabel=r'Confidence-weighted, tail-adjusted model average $\bar\alpha$',
           ylabel='Validation next-character accuracy (%)')
    ax.grid(axis='y')
    ax.text(2.015,27.3,r'$\bar\alpha=2$',fontsize=10,color='#798895')
    for step,offset in [(500,(-100,-13)),(2000,(60,-14)),(8000,(-28,-45)),(20000,(25,-27))]:
        r=next(r for r in active if r['step']==step)
        text=f'{step:,} updates'
        if step==20000:text+='\n'+f"{r['validation_accuracy_percent_mean']:.2f}% accuracy"
        ax.annotate(text,(r['alpha_mean'],r['validation_accuracy_percent_mean']),
                    xytext=offset,textcoords='offset points',fontsize=9.8,
                    color=cmap(norm(step)),arrowprops=dict(arrowstyle='-',color=cmap(norm(step)),lw=.9))
    inset=ax.inset_axes([.63,.58,.33,.36])
    allx=np.array([r['alpha_mean'] for r in summaries]);ally=np.array([r['validation_accuracy_percent_mean'] for r in summaries])
    inset.errorbar(allx,ally,xerr=[r['alpha_ci95_half'] for r in summaries],
                   yerr=[r['validation_accuracy_percent_ci95_half'] for r in summaries],
                   fmt='none',ecolor='#9BAAB9',elinewidth=.4,alpha=.5)
    inset.plot(allx,ally,color='#7E92A6',lw=1)
    inset.scatter(allx,ally,c=[r['step'] for r in summaries],cmap=cmap,norm=norm,s=10,edgecolors='none')
    inset.axvline(2,color='#798895',ls='--',lw=.65)
    inset.set(xlim=(1.75,6.9),ylim=(0,60),xticks=[2,4,6],yticks=[0,30,60])
    inset.tick_params(labelsize=8)
    inset.set_title('Full run, including initialization',fontsize=8.7,pad=6)
    inset.set_xlabel(r'$\bar\alpha$',fontsize=9,labelpad=0)
    inset.set_ylabel('Accuracy (%)',fontsize=8,labelpad=1)
    inset.grid(axis='y',lw=.5)
    inset.annotate('Initialization',(allx[0],ally[0]),xytext=(-75,18),
                   textcoords='offset points',fontsize=7.5,color=BLUE,
                   arrowprops=dict(arrowstyle='-',color=BLUE,lw=.6))
    cax=fig.add_axes([.915,.20,.018,.61])
    cb=fig.colorbar(dots,cax=cax,ticks=[0,5000,10000,15000,20000])
    cb.ax.set_yticklabels(['0','5k','10k','15k','20k'])
    cb.ax.tick_params(labelsize=9)
    cb.set_label('Optimizer updates',fontsize=10,labelpad=8)
    cb.outline.set_visible(False)
    fig.text(.105,.090,'Main view: all 40 trained measurements (500–20,000 updates). Inset includes initialization.',
             fontsize=9.0,color='#586878')
    fig.text(.105,.054,'Horizontal and vertical bars: separate 95% Student-t CIs across five seeds; no smoothing.',
             fontsize=9.0,color='#586878')
    save(fig,'SGDM_Shakespeare_Accuracy_vs_Alpha_Every_500_Updates')


def epochs(rows,summaries):
    fig,ax=plt.subplots(figsize=(9.3,5.8))
    fig.subplots_adjust(left=.105,right=.965,bottom=.20,top=.75)
    fig.text(.105,.96,'SHAKESPEARE GPT  ·  SGD WITH MOMENTUM',fontsize=10,color=BLUE,weight='bold')
    fig.text(.105,.906,r'Average $\bar\alpha$ versus training epochs',fontsize=19,weight='bold')
    fig.text(.105,.861,'Every 500 updates · all 41 measurements · five-seed mean and 95% confidence band',fontsize=10.5,color='#586878')
    for seed in SEEDS:
        group=sorted([r for r in rows if r['seed']==seed],key=lambda r:r['step'])
        ax.plot([r['equivalent_epochs'] for r in group],[r['alpha'] for r in group],color=BLUE,alpha=.15,lw=.8,zorder=1)
    e=np.array([r['equivalent_epochs'] for r in summaries]);a=np.array([r['alpha_mean'] for r in summaries]);ci=np.array([r['alpha_ci95_half'] for r in summaries])
    ax.fill_between(e,a-ci,a+ci,color=BLUE,alpha=.17,lw=0,zorder=2,label='95% CI across five seeds')
    ax.plot(e,a,color=BLUE,lw=2,marker='o',ms=3,zorder=3,label='Five-seed mean; every 500 updates')
    ax.axhline(2,color=ORANGE,ls=(0,(5,4)),lw=1.1,label=r'Reference: $\bar\alpha=2$')
    ax.set(xlabel='Equivalent training epochs',ylabel=r'Confidence-weighted, tail-adjusted $\bar\alpha$',xlim=(-.12,15.75),ylim=(1.65,7.15))
    ax.set_xticks([0,3,6,9,12,15]);ax.set_yticks([2,3,4,5,6,7]);ax.grid(axis='y')
    top=ax.secondary_xaxis('top',functions=(lambda x:x*TARGETS/BATCH_TARGETS,lambda x:x*BATCH_TARGETS/TARGETS))
    top.set_xticks([0,2000,5000,10000,15000,20000],['0','2k','5k','10k','15k','20k'])
    top.set_xlabel('Optimizer updates',fontsize=10,labelpad=8,color='#586878');top.tick_params(labelsize=9,colors='#586878')
    ax.legend(frameon=False,loc='upper right',fontsize=9.5)
    for step,offset in [(2000,(27,42)),(20000,(-92,42))]:
        r=next(r for r in summaries if r['step']==step)
        ax.scatter(r['equivalent_epochs'],r['alpha_mean'],s=42,facecolor='white',edgecolor=BLUE,lw=1.6,zorder=5)
        ax.annotate(f'{step:,} updates\n'+rf"$\bar\alpha={r['alpha_mean']:.3f}$",(r['equivalent_epochs'],r['alpha_mean']),
                    xytext=offset,textcoords='offset points',color=BLUE,fontsize=10,
                    arrowprops=dict(arrowstyle='-',color='#8799AA',lw=.8))
    fig.text(.105,.073,'Equivalent epochs = updates × 768 / 1,003,853 training targets.',fontsize=9.3,color='#586878')
    fig.text(.105,.037,'Random windows with replacement; confidence intervals measure seed uncertainty, not layer dispersion.',fontsize=9.3,color='#586878')
    save(fig,'SGDM_Shakespeare_Alpha_vs_Epochs_Every_500_Updates')


def main():
    rows,summaries=load();style();trajectory(summaries);epochs(rows,summaries)
    with (ROOT/'sgdm_stepwise_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    audit=dict(archive_commit='23ba932c01d63653985c28ef9df5ef3804ee4297',source_run=45386899611,
               n_seeds=5,n_observations_per_seed=41,n_seed_measurements=205,
               measurement_steps=STEPS,accuracy_split='validation',accuracy_metric='full-split next-character accuracy',
               model_alpha='ordinary fitted alpha, weights sqrt(num_pl_spikes)/(D+0.02), all18unique matrices, tied embedding once',
               seed_weight='equal',uncertainty='95% Student-t intervals,df4; pointwise; marginal per axis',
               data_sha256=hashlib.sha256((ROOT/'sgdm_seed_measurements.csv').read_bytes()).hexdigest(),
               plot_scope='All41measurements shown; accuracy main view500..20000,inset0..20000; alpha epoch plot0..20000',
               smoothing=False,training_updates_performed=0,
               training_accuracy_limitation='Original history contains validation accuracy and sampled training loss only; true full training accuracy exists at retained2k/20k checkpoints, not at every500updates.')
    (ROOT/'plot_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(dict(n_points=41,n_seeds=5,accuracy_split='validation',figures=[p.name for p in ROOT.glob('*.png')]),indent=2))


if __name__=='__main__':main()
