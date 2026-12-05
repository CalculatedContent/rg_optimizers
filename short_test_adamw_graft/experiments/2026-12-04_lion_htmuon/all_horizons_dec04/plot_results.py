from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator, FixedLocator, FuncFormatter

out=Path(__file__).resolve().parent
names={'lionplus':'Lion+', 'htmuon':'HTMuon', 'adamw':'AdamW', 'adamh':'AdamH',
       'sgdm':'SGDM', 'graft':'Modified AdamW', 'kronh':'Kron-PSGD+H', 'muonh':'MuonH'}
order=['lionplus','htmuon','adamw','adamh','sgdm','graft','kronh','muonh']
colors=dict(zip(order,['#b34426','#27658d','#73509c','#795c32','#466343','#667486','#126e68','#445997']))
splits=['test','validation','train']
titles={'test':'Test','validation':'Validation','train':'Training'}
fg='#1a333b'; light='#49616a'; grid='#dde6e6'; accent='#086e74'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':fg,'axes.labelcolor':fg,
'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a2b5b7','xtick.color':light,'ytick.color':light,
'axes.titlelocation':'left','axes.axisbelow':True,'pdf.fonttype':42,'savefig.facecolor':'white'})
cm=LinearSegmentedColormap.from_list('step',['#495385','#147b9e','#15816f','#9d8336','#b44a29'])
def tidy(data):
    return data.rename(columns={'arm':'optimizer',**{s+'_ppl':s for s in splits}})
all_data=pd.read_csv(out/'Shakespeare-per-seed.csv')
all_data['optimizer']=all_data.optimizer.map({v:k for k,v in names.items()})
assert all_data.optimizer.notna().all()
base=all_data[all_data.step<=20000].copy()
assert len(base)==1640 and base.groupby('optimizer').size().eq(205).all()
assert (base[base.step==20000][splits+['alpha']].notna()).all().all()
def stats(df):
    rows=[]
    for (arm,step),block in df.groupby(['optimizer','step']):
        for col in splits:
            d=block.dropna(subset=['alpha',col]); n=len(d)
            if n:
                mult=t.ppf(.975,n-1)/math.sqrt(n) if n>1 else np.nan
                rows.append([arm,step,col,n,d.alpha.mean(),d[col].mean(),d.alpha.std()*mult,d[col].std()*mult])
    return pd.DataFrame(rows,columns=['optimizer','step','split','n','alpha','ppl','alpha_ci95','ppl_ci95'])
s=stats(base)
def head(fig,title,sub):
    fig.text(.09,.953,title,fontsize=18.2,weight='bold')
    fig.text(.09,.915,sub,fontsize=10,color=light)
def style(ax):
    ax.tick_params(length=3,pad=3,labelsize=9.2)
    ax.grid(axis='y',color=grid,lw=.7)
def endpoint():
    fig,ax=plt.subplots(figsize=(7.8,5.25));fig.subplots_adjust(left=.105,right=.958,top=.825,bottom=.188)
    head(fig,'Test perplexity at 20,000 steps','Tiny Shakespeare  ·  Five matched seeds for each optimizer')
    a=s[(s.step==20000)&(s.split=='test')].set_index('optimizer')
    xy={'sgdm':(2.18,5.45),'lionplus':(1.47,5.19),'adamh':(1.52,4.94),'graft':(2.96,5.19),
        'adamw':(3.11,5.025),'muonh':(4.60,4.845),'kronh':(3.15,4.77),'htmuon':(4.85,5.28)}
    ax.axvline(2,color='#8a9b9c',ls='--',lw=.9)
    for arm,r in a.iterrows():
        ax.errorbar(r.alpha,r.ppl,xerr=r.alpha_ci95,yerr=r.ppl_ci95,fmt='o',color=colors[arm],ms=5.8,capsize=3,lw=1.1)
        ax.annotate(names[arm],(r.alpha,r.ppl),xytext=xy[arm],fontsize=10.9,color=colors[arm],weight='bold',
            va='center',arrowprops=dict(arrowstyle='-',color=colors[arm],lw=.7,shrinkA=1,shrinkB=5))
    style(ax);ax.set_xlim(1.36,5.64);ax.set_ylim(4.72,5.54);ax.set_xlabel('Confidence-weighted k/N mean layer α',fontsize=11)
    ax.set_ylabel('Test perplexity (per character)',fontsize=11)
    fig.text(.105,.058,'Bars show 95% t intervals across seeds on both axes. Dashed line marks α = 2.',fontsize=9,color=light)
    return fig
def yscale(ax,low,high):
    if high/low>2.8:
        ax.set_yscale('log');ticks=[v for v in [1,2,3,4,5,6,8,10,15,25,40,65,100,150] if low*.92<=v<=high*1.12]
        ax.yaxis.set_major_locator(FixedLocator(ticks));ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'))
        ax.minorticks_off();ax.set_ylim(low*.91,high*1.12)
    else:
        ax.set_ylim(low-.08*(high-low),high+.10*(high-low));ax.yaxis.set_major_locator(MaxNLocator(4))
def trajectory(split,low=0):
    fig,axes=plt.subplots(4,2,figsize=(7.6,9.9),sharey=True)
    fig.subplots_adjust(left=.10,right=.970,top=.845,bottom=.112,hspace=.53,wspace=.23)
    fig.text(.10,.96,f'{titles[split]} perplexity vs. mean layer α',fontsize=19,weight='bold')
    fig.text(.10,.929,'Tiny Shakespeare  ·  '+('5,000–20,000 steps' if low else 'Initialization through 20,000 steps'),fontsize=10.5,color=light)
    cb=fig.colorbar(ScalarMappable(norm=Normalize(low,20000),cmap=cm),cax=fig.add_axes([.55,.900,.40,.009]),orientation='horizontal')
    ticks=list(range(low,20001,5000));cb.set_ticks(ticks,labels=[str(x//1000)+'k' if x else '0' for x in ticks])
    cb.outline.set_visible(False);cb.ax.tick_params(length=2,pad=1,labelsize=8)
    fig.text(.10,.896,'Color shows training step',fontsize=9.2,color=light)
    norm=Normalize(low,20000);full=s[(s['split']==split)&(s.step>=low)]
    stable=full[full.n==5]
    lo=min((stable.ppl-stable.ppl_ci95).min(),full.ppl.min());hi=max((stable.ppl+stable.ppl_ci95).max(),full.ppl.max())
    for ax,arm in zip(axes.flat,order):
        item=full[full.optimizer==arm].sort_values('step');d=item[item.n==5];part=item[item.n<5]
        ax.set_title(names[arm],loc='left',fontsize=12,weight='bold',pad=3);style(ax)
        for _,block in d.groupby((d.step.diff()!=500).cumsum()):
            ax.plot(block.alpha,block.ppl,color='#809296',lw=.8,zorder=1)
        for r in d.itertuples():
            c=cm(norm(r.step));ax.errorbar(r.alpha,r.ppl,xerr=r.alpha_ci95,yerr=r.ppl_ci95,fmt='none',ecolor=c,lw=.7,alpha=.62,zorder=2)
            ax.scatter(r.alpha,r.ppl,s=13,color=c,edgecolor='white',linewidth=.22,zorder=3)
        if len(part):
            ax.scatter(part.alpha,part.ppl,s=14,facecolors='none',edgecolors=[cm(norm(i)) for i in part.step],linewidths=.8,zorder=2)
        end=d[d.step==20000]
        ax.scatter(end.alpha,end.ppl,marker='D',s=34,c=[cm(1.)],edgecolor=fg,linewidth=.7,zorder=4)
        left=min((d.alpha-d.alpha_ci95).min(),item.alpha.min()); right=max((d.alpha+d.alpha_ci95).max(),item.alpha.max())
        pad=max(.06,.073*(right-left));ax.set_xlim(left-pad,right+pad)
        if left-pad<2<right+pad: ax.axvline(2,color='#8ea0a1',lw=.7,ls='--')
        ax.xaxis.set_major_locator(MaxNLocator(4))
        yscale(ax,lo,hi)
    fig.supylabel(titles[split]+' perplexity'+(' (log scale)' if hi/lo>2.8 else ''),x=.018,y=.47,fontsize=11)
    fig.supxlabel('Confidence-weighted k/N mean layer α  ·  x range varies by panel',y=.066,fontsize=10.7)
    fig.text(.10,.035,'Filled points and bars: five-seed means and 95% t intervals. Diamonds: 20,000 steps.',color=light,fontsize=8.9)
    fig.text(.10,.016,'Open circles show available subsets (1–4 seeds); their individual values are in the CSV.',color=light,fontsize=8.8)
    return fig
def draw_comparison():
    for name,fig in [('Shakespeare-eight-optimizers-20k',endpoint()),('Shakespeare-test-trajectories-5k-20k',trajectory('test',5000))]:
        fig.savefig(out/(name+'.png'),dpi=200,bbox_inches=None)
        plt.close(fig)
def fmt_steps(n):
    return f'{int(n):,}'
def long_figure(split,measured,by_step):
    fig,axes=plt.subplots(4,2,figsize=(7.85,10.7))
    fig.subplots_adjust(left=.102,right=.97,top=.824,bottom=.107,hspace=.72,wspace=.28)
    fig.text(.102,.955,f'{titles[split]} perplexity past 20,000 steps',fontsize=19,weight='bold')
    fig.text(.102,.923,'Tiny Shakespeare  ·  Five-seed means and single-seed continuations',fontsize=10.4,color=light)
    cb=fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap=cm),cax=fig.add_axes([.57,.895,.35,.008]),orientation='horizontal')
    cb.set_ticks([0,1],labels=['20,000','last step shown']);cb.outline.set_visible(False);cb.ax.tick_params(labelsize=8,pad=1,length=2)
    fig.text(.102,.892,'Color follows steps within each panel',fontsize=9.2,color=light)
    specs=[('sgdm',5),('adamw',5),('graft',5),None,('kronh',5),('muonh',5),('kronh',1),('muonh',1)]
    for ax,spec in zip(axes.flat,specs):
        if spec is None:
            ax.axis('off')
            note = ('Training perplexity uses the full\ntraining split. AdamW, modified\nAdamW and SGDM also archived\nsampled training perplexity, available\nseparately in the seed-level CSV.' if split=='train' else
                    'The two bottom panels track seed\n1340. A single run has no across-\nseed error bar. Axis ranges vary\nby panel to show the trajectories.')
            ax.text(.03,.84,note,va='top',ha='left',color=light,fontsize=9.6,linespacing=1.5);continue
        arm,n=spec
        if n==5:
            d=by_step[(by_step.optimizer==arm)&(by_step['split']==split)&(by_step.step>=20000)&(by_step.n==5)].copy()
        else:
            d=measured[(measured.optimizer==arm)&(measured.seed==1340)&(measured.step>=20000)].dropna(subset=[split]).copy()
            d['ppl']=d[split];d['alpha_ci95']=0.;d['ppl_ci95']=0.
        ax.set_title(names[arm],fontsize=12,weight='bold',pad=16)
        if d.empty: ax.axis('off');continue
        h=d.step.max()
        sub=f"20,000–{fmt_steps(h)} steps" if h>20000 else "20,000 steps only"
        ax.text(0,1.035,sub+('  ·  5 seeds' if n==5 else '  ·  seed 1340'),transform=ax.transAxes,color=light,fontsize=8.2)
        style(ax);norm=Normalize(20000,max(20500,h));d=d.sort_values('step')
        cvals=cm(norm(d.step.to_numpy(dtype=float)))
        for _,seg in d.groupby(d.step.diff().ne(500).cumsum()):
            ax.plot(seg.alpha,seg.ppl,color='#72858b',alpha=.50,lw=.65,zorder=1)
        if n==5:
            ax.errorbar(d.alpha,d.ppl,xerr=d.alpha_ci95,yerr=d.ppl_ci95,fmt='none',ecolor=cvals,alpha=.28,elinewidth=.65,zorder=2)
        ax.scatter(d.alpha,d.ppl,s=12 if n==5 else 9,c=cvals,linewidths=0,zorder=3)
        r=d.iloc[-1];ax.scatter(r.alpha,r.ppl,s=32,marker='D',facecolor=cm(1.),edgecolor=fg,linewidth=.7,zorder=4)
        low=(d.alpha-d.alpha_ci95).min();hi=(d.alpha+d.alpha_ci95).max();pad=max(.055,.07*(hi-low))
        ax.set_xlim(low-pad,hi+pad)
        lowy=(d.ppl-d.ppl_ci95).min();hiy=(d.ppl+d.ppl_ci95).max();pad=max(.045,(hiy-lowy)*.08)
        ax.set_ylim(lowy-pad,hiy+pad)
        if low-pad<=2<=hi+pad:ax.axvline(2,ls='--',color='#94a6a6',lw=.8)
        for a in [ax.xaxis,ax.yaxis]:a.set_major_locator(MaxNLocator(4))
    fig.supylabel(titles[split]+' perplexity',x=.018,y=.485,fontsize=11)
    fig.supxlabel('Confidence-weighted k/N mean layer α',y=.058,fontsize=10.9)
    fig.text(.10,.028,'Diamonds mark the last measured step. Bars on five-seed means are pointwise 95% t intervals.',fontsize=8.7,color=light)
    return fig

def seed_extensions():
    fig,axs=plt.subplots(3,2,figsize=(8,8.4));fig.subplots_adjust(left=.115,right=.96,top=.845,bottom=.15,wspace=.37,hspace=.57)
    head(fig,'Continuation checkpoints by seed','Kron-PSGD+H and MuonH  ·  20,000–32,500 steps')
    hues=['#47568a','#a85032','#126d74','#9a711e','#6b457c']
    for j,arm in enumerate(['kronh','muonh']):
        for i,split in enumerate(splits):
            ax=axs[i,j];ax.set_title(names[arm],fontsize=11.3,weight='bold',pad=5)
            for seed,d in all_data[(all_data.optimizer==arm)&all_data.step.between(20000,32500)].groupby('seed'):
                d=d.dropna(subset=[split]).sort_values('step');color=hues[seed-1340]
                ax.plot(d.alpha,d[split],'.-',ms=2.8,lw=.65,color=color,alpha=.73,label=str(seed))
                ax.scatter(d.alpha.iloc[-1],d[split].iloc[-1],s=19,marker='D',color=color)
            ax.set_ylabel(titles[split]+' perplexity',fontsize=9.5)
            style(ax);ax.xaxis.set_major_locator(MaxNLocator(4));ax.yaxis.set_major_locator(MaxNLocator(4))
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.055),ncol=5,frameon=False,fontsize=9.3)
    fig.supxlabel('Confidence-weighted k/N mean layer α',fontsize=11,y=.109)
    fig.text(.10,.027,'Each line follows one seed. Diamonds mark its last observation in the displayed window.',fontsize=9,color=light)
    return fig

def sampled_training():
    fig,axs=plt.subplots(3,1,figsize=(7,8.5))
    fig.subplots_adjust(left=.15,right=.95,top=.83,bottom=.13,hspace=.57)
    head(fig,'Sampled training perplexity','Fixed 15,360-target training sample  ·  5 matched seeds')
    for arm,ax in zip(['sgdm','adamw','graft'],axs):
        d=all_data[(all_data.optimizer==arm)&(all_data.step>=500)].dropna(subset=['sampled_train'])
        g=d.groupby('step');m=g[['alpha','sampled_train']].mean();ci=g[['alpha','sampled_train']].sem()*t.ppf(.975,4)
        assert (g.size()==5).all()
        color=cm(Normalize(500,m.index.max())(m.index.to_numpy(dtype=float)))
        ax.plot(m.alpha,m.sampled_train,color='#87999b',lw=.7)
        ax.errorbar(m.alpha,m.sampled_train,xerr=ci.alpha,yerr=ci.sampled_train,fmt='none',ecolor=color,elinewidth=.6,alpha=.40)
        ax.scatter(m.alpha,m.sampled_train,c=color,s=9,linewidths=0);ax.scatter(m.alpha.iloc[-1],m.sampled_train.iloc[-1],marker='D',s=28,c=[cm(1.)],edgecolor=fg,linewidth=.7)
        ax.set_title(names[arm]+'  ·  500–'+fmt_steps(m.index.max())+' steps',fontsize=11,weight='bold',pad=5)
        ax.set_ylabel('Sampled train PPL',fontsize=9.7);style(ax)
        ax.xaxis.set_major_locator(MaxNLocator(6));ax.yaxis.set_major_locator(MaxNLocator(4))
    fig.supxlabel('Confidence-weighted k/N mean layer α',fontsize=11,y=.065)
    fig.text(.11,.031,'Bars are 95% t intervals across seeds. Diamonds mark the final step.',color=light,fontsize=9)
    return fig


def write_all():
    all_stats=stats(all_data)
    visible=all_stats.copy()
    visible['optimizer']=visible.optimizer.map(names)
    visible.to_csv(out/'Shakespeare-checkpoint-means.csv',index=False)
    draw_comparison()
    with PdfPages(out/'Shakespeare-perplexity-and-alpha.pdf') as pdf:
        fig=endpoint();pdf.savefig(fig);plt.close(fig)
        for split in splits:
            for low in [5000,0]:
                fig=trajectory(split,low);pdf.savefig(fig);plt.close(fig)
            fig=long_figure(split,all_data,all_stats);pdf.savefig(fig)
            if split=='test':fig.savefig(out/'Shakespeare-long-test-trajectories.png',dpi=200)
            plt.close(fig)
        for factory in [seed_extensions,sampled_training]:
            fig=factory();pdf.savefig(fig);plt.close(fig)
if __name__=='__main__':
    write_all()
