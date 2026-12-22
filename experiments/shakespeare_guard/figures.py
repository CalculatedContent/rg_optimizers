"""Based on tables generated with summarize.py. Re-create published PNG plots."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':'#142E44',
 'axes.labelcolor':'#19364C','axes.edgecolor':'#ACC2CF','axes.titleweight':'bold','axes.titlecolor':'#142E44',
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'xtick.color':'#3D5566','ytick.color':'#3D5566',
 'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True,'figure.facecolor':'white','axes.facecolor':'white'})
C={'guard':'#BF3D24','neutral':'#006D76','random':'#7661AF','language':'#406298','matched_lm':'#A37618'}
LABEL={'guard':'Threat','neutral':'Time of day','random':'Shuffled','language':'Shakespeare LM','matched_lm':'Same text LM'}
arms=list(C)
table=Path('tables')
b=pd.read_csv(table/'block.csv')
m=pd.read_csv(table/'training_mean.csv')
out=Path('figures')
out.mkdir(exist_ok=True)
def style(ax):
    ax.grid(axis='y',color='#DCE5EB',lw=.8)
    ax.tick_params(pad=6)
    ax.set_xticks(range(4),['0 · Input','1','2','3 · Output'])
def finish(fig,name):
    fig.savefig(out/f'{name}.png',dpi=180,bbox_inches='tight',pad_inches=.2)
    plt.close(fig)
def plot_profiles():
    fig,axs=plt.subplots(2,2,figsize=(10,7.4))
    fig.subplots_adjust(top=.79,bottom=.1,hspace=.37,wspace=.18)
    fig.text(.09,.945,'Where does α fall below 2?',weight='bold',fontsize=20)
    fig.text(.09,.893,'Final checkpoint   /   5 seeds × 6 matrices per block   /   Proportion of valid fits with α < 2',fontsize=11)
    for (r,k),(c,metric) in [(a,d) for a in enumerate(['dW','W']) for d in enumerate(['low','low_mle'])]:
        ax=axs[r,c]
        f=b[(b.kind==k)&(b.step==1024)]
        style(ax)
        for arm in reversed(arms):
            d=f[f.arm==arm].sort_values('block')
            ax.plot(d.block,d[metric],color=C[arm],marker='o' if arm=='guard' else ('s' if arm=='neutral' else 'D'),
                    linewidth=2.7 if arm in arms[:2] else 1.5,markersize=6 if arm in arms[:2] else 4,
                    ls='-' if arm in arms[:2] else '--',label=LABEL[arm])
        ax.set_ylim(-.04,1.04)
        ax.set_yticks(np.arange(0,1.01,.25))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(('Updates ΔW' if r==0 else 'Full weights W')+('   /   Slope-MP' if c==0 else '   /   MLE'),loc='left',pad=9)
    handles,labs=axs[0,0].get_legend_handles_labels()
    fig.legend(handles[::-1],labs[::-1],loc='upper left',bbox_to_anchor=(.08,.876),ncol=5,frameon=False,columnspacing=1.6)
    fig.text(.09,.017,'Blocks include Q, K, V, O, FC1 and FC2. Embeddings are excluded. Overlapping lines indicate equal shares.',size=9)
    finish(fig,'depth')
def plot_training():
    fig,axs=plt.subplots(2,2,figsize=(10,7.4))
    fig.subplots_adjust(top=.79,bottom=.1,hspace=.37,wspace=.22)
    fig.text(.09,.945,'Learning, generalization and retention',weight='bold',fontsize=20)
    fig.text(.09,.893,'Mean across 5 paired seeds   /   Binary choices for classification   /   Log scale for training steps',fontsize=11)
    for ax,key,title in zip(axs.flat,['train_acc','test_acc','val_loss','test_lm_ppl'],
        ['Training accuracy','Held-out accuracy','Validation loss in nats','Shakespeare test perplexity']):
        style(ax)
        for arm in (arms if key=='test_lm_ppl' else arms[:3]):
            d=m[(m.arm==arm)&(m.step>0)]
            ax.plot(d.step,d[key],color=C[arm],marker='o',lw=2,ms=5,label=LABEL[arm])
        ax.set_xscale('log',base=2)
        ax.set_xticks([1,4,16,64,256,1024],['1','4','16','64','256','1,024'])
        if key.endswith('_acc'):
            ax.set_ylim(.32,1.04)
            ax.set_yticks([.4,.5,.6,.7,.8,.9,1])
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.axhline(.5,lw=.9,color='#415A6D',ls=':')
        if key=='test_lm_ppl':
            ax.set_yscale('log')
            from matplotlib.ticker import FuncFormatter,LogLocator
            ax.yaxis.set_major_locator(LogLocator(base=10,subs=(1,2,5)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{y:,.0f}'))
            ax.set_title(title+'   /   log scale',loc='left',pad=9)
        else: ax.set_title(title,loc='left',pad=9)
    handles,labs=axs[1,1].get_legend_handles_labels()
    fig.legend(handles,labs,loc='upper left',bbox_to_anchor=(.08,.876),ncol=5,frameon=False,columnspacing=1.6)
    fig.text(.09,.017,'Every run starts from a validation-selected AdamW checkpoint. Lower perplexity means better text prediction.',size=9)
    finish(fig,'learning')
if __name__=='__main__':
    plot_profiles()
    plot_training()
