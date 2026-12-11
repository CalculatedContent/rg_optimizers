"""Build the line-plot atlas from the frozen per-matrix refits."""
import numpy as np,pandas as pd,matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter, MaxNLocator, FixedLocator, NullFormatter
from pathlib import Path
from itertools import product
src=Path('results');out=Path('plots');out.mkdir(exist_ok=True)
d=pd.read_csv(src/'sharp_mp.csv');p=pd.read_csv(src/'perplexity.csv')
arms=['SGDM','AdamW'];base=d[d.arm.isin(arms)].copy(); arch=d[~d.arm.isin(arms)].copy()
base['alpha_fit']=base.alpha.where(base.converged)
tr=base[base.step>0]
cs=['#1761B3','#08977D','#8757B5','#D84A18','#8F6700']
ink='#132D43';grey='#455E72';ref='#526575';light='#DAE5ED'
mpl.rcParams.update({'font.family':['Lato','DejaVu Sans'],'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'axes.labelcolor':grey,'xtick.color':grey,'ytick.color':grey,'xtick.major.size':0,'ytick.major.size':0,'lines.solid_capstyle':'round','font.size':12,'text.color':ink,'axes.titlecolor':ink,'pdf.fonttype':42,'axes.unicode_minus':False})
names={'K':'Keys','Q':'Queries','V':'Values','O':'Attention output','MLP_IN':'MLP input','MLP_OUT':'MLP output','Token':'Token embedding','Position':'Position embedding'}
anames={'m3_qk':'M3-QK','m3_full':'M3-Full','bounded_streams':'Bounded streams','qk_projection_mix':'QK projection mix','realformer':'RealFormer'}
med=tr.groupby(['arm','step','role','block'],dropna=False).agg(alpha=('alpha_fit','median'),n_seeds=('seed','nunique'),ppl=('validation_ppl','median'),gap=('erg_abs_gap_fixed','median')).reset_index()
med=med[med.n_seeds==5];med.to_csv(src/'five_seed_medians.csv',index=False)
def header(fig,title,sub,tag='SHAKESPEARE   /   SHARP MP',labels=None,large=False):
    fig.text(.055,.958,tag,color=grey,fontsize=12.5,weight='bold')
    fig.text(.053,.908,title,fontsize=25 if large else 23,fontweight='bold')
    fig.text(.055,.872,sub,fontsize=13 if large else 12.5,color=grey)
    if labels:
        lines=[Line2D([],[],lw=2.5,marker='o',ms=6.3,color=cs[i],mec='white',mew=.8) for i in range(len(labels))]
        fig.legend(lines,labels,loc='upper left',bbox_to_anchor=(.055,.851),borderaxespad=0,borderpad=0,frameon=False,ncol=5,fontsize=13 if large else 12,columnspacing=1.7,handlelength=2,handletextpad=.5)
def footer(fig,note,pg):
    fig.add_artist(Line2D([.055,.945],[.065,.065],lw=.8,color=light,transform=fig.transFigure))
    fig.text(.055,.027,note,color=grey,fontsize=11.2)
    fig.text(.945,.027,str(pg).zfill(2),ha='right',color=grey,fontsize=11.2,weight='bold')
def format_ax(ax,arm,x='step',alpha=True,large=False):
    ax.grid(axis='y',color=light,linewidth=.8)
    ax.tick_params(labelsize=12.3 if large else 10.7,pad=4)
    if x=='step':
        stop=200 if arm=='SGDM' else 100
        ticks=[0,50,100,150,200] if stop==200 else [0,20,40,60,80,100]
        if large: ticks[0]=2
        ax.set_xlim(-.025*stop,1.025*stop);ax.set_xticks(ticks,['0' if not j else f'{j}k' for j in ticks])
    if alpha:ax.axhline(2,color=ref,ls=(0,(3,3)),lw=1.25,zorder=1)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=4,steps=[1,2,2.5,4,5,10]))
def trace(ax,x,y,color,steps=None,wide=False,flags=None,k=None):
    x=np.asarray(x);y=np.asarray(y)
    lw=2.4 if wide else 1.55
    sz=6.3 if wide else 4.6
    if steps is not None and len(x)>1 and np.asarray(steps)[-2]==100000 and np.asarray(steps)[-1]==200000:
        ax.plot(x[-2:],y[-2:],color=color,lw=lw*.83,ls=(0,(3,3)),zorder=2)
        ax.plot(x[:-1],y[:-1],color=color,lw=lw,zorder=2)
    else:ax.plot(x,y,color=color,lw=lw,zorder=2)
    ax.plot(x,y,ls='',marker='o',color=color,mec='white',mew=.75 if wide else .45,ms=sz,zorder=3)
    if k is not None:
        b=(np.asarray(k)==0);ax.plot(x[b],y[b],ls='',marker='o',mfc='white',mec=color,ms=sz+.3,mew=1.2,zorder=4)
    if flags is not None:
        b=(np.asarray(flags)=='bound');ax.plot(x[b],y[b],ls='',marker='^',mfc=color,mec='white',ms=6.6,mew=.6,zorder=5)
def titled(ax,title,large=False):
    ax.set_title(title,loc='left',fontweight='bold',fontsize=16 if large else 13.6,pad=8)
def save(fig,pdf,k,file=None):
    if file:fig.savefig(out/file,dpi=190,facecolor='white')
    pdf.savefig(fig);plt.close(fig);print(k,file or '',flush=True)
def overview(pdf):
    fig,axes=plt.subplots(2,2,figsize=(11.5,9.4))
    fig.subplots_adjust(left=.097,right=.949,top=.755,bottom=.143,wspace=.19,hspace=.47)
    header(fig,'Key and query exponents across training','Each line shows the median of five seeds at shared checkpoints from step 2,000 onward.',labels=['Block '+str(j) for j in range(4)],large=True)
    for row,arm in enumerate(arms):
        for col,role in enumerate(('K','Q')):
            ax=axes[row,col];titled(ax,f'{arm}   ·   {names[role]} ({role})',True)
            format_ax(ax,arm,large=True);ax.set_ylim((1.25,3.29) if row==0 else (1.59,2.68))
            ax.set_yticks([1.5,2,2.5,3] if row==0 else [1.6,1.8,2,2.2,2.4,2.6])
            for j in range(4):
                g=med[(med.arm==arm)&(med.role==role)&(med.block==j)].sort_values('step')
                trace(ax,g.step/1000,g.alpha,cs[j],g.step,True)
            if not col:ax.set_ylabel('Sharp MP α',fontsize=13)
            if row==1:ax.set_xlabel('Training step',fontsize=13,labelpad=6)
    footer(fig,'The horizontal line marks α = 2. No SGDM weights were saved between 100k and 200k. See pages 3–4 for each seed.',1)
    save(fig,pdf,1,'Sharp_MP_KQ.png')
def ppl(pdf):
    fig,axes=plt.subplots(2,2,figsize=(12,9.5));fig.subplots_adjust(left=.09,right=.96,top=.76,bottom=.137,wspace=.2,hspace=.42)
    header(fig,'Validation perplexity across training','Lines use every logged validation result. Dots mark the checkpoints with weights for a new fit.',labels=[f'Seed {k}' for k in range(1340,1345)])
    for j,arm in enumerate(arms):
        for i in range(2):
            ax=axes[i,j];format_ax(ax,arm,alpha=False);titled(ax,f'{arm}   ·   '+('All evaluations' if i==0 else 'From step 15,000'))
            for seed in range(1340,1345):
                g=p[(p.arm==arm)&(p.seed==seed)].sort_values('step')
                if i:g=g[g.step>=15000]
                c=cs[seed-1340]
                ax.plot(g.step/1000,g.validation_ppl,color=c,lw=1.18,alpha=.92)
                b=g[g.weights_available==1];ax.plot(b.step/1000,b.validation_ppl,'o',ms=4.9,color=c,mec='white',mew=.55)
            if i==0:
                ax.set_yscale('log');ax.set_yticks([4,5,7,10,20,40,65],[4,5,7,10,20,40,65]);ax.yaxis.set_minor_formatter(NullFormatter())
            else:
                ax.set_xlim((13,204) if j==0 else (14,102));ax.set_xlabel('Training step')
                if j==0:ax.set_xticks([20,50,100,150,200],['20k','50k','100k','150k','200k'])
            if j==0:ax.set_ylabel('Validation PPL'+(' (log scale)' if i==0 else ''))
    footer(fig,'Each baseline logged validation PPL every 500 updates. The best state for each seed is included in the refits.',2)
    save(fig,pdf,2,'Validation_PPL.png')
def detail(pdf,roles,pg,mode):
    fig,axes=plt.subplots(4,2,figsize=(12,12.7));fig.subplots_adjust(left=.091,right=.954,top=.77,bottom=.124,wspace=.195,hspace=.48)
    lbl=names[roles[0]] if len(roles)==1 else 'Embeddings'
    heading={'full':'α at every saved state','trained':'α after initialization','ppl':'α versus validation perplexity','erg':'Absolute ERG gap'}[mode]
    note={'full':'Open dots mark zero selected tail modes. Triangles mark a fit bound. Failed fits leave a gap.','trained':'Each line follows one seed. Dots mark all trained checkpoints, including saved validation-best weights.','ppl':'Each line follows one seed in training order. A reversal in perplexity makes the line double back.','erg':'The gap counts the modes between the fixed-gauge trace-log crossing and the fitted tail size.'}[mode]
    header(fig,lbl+'   /   '+heading,note,labels=[f'Seed {k}' for k in range(1340,1345)])
    if len(roles)>1:
        for a in axes[2:,:].flat:a.remove()
        for i,j in product(range(2),range(2)):axes[i,j].set_position([.091+.47*j,.51-.35*i,.39,.242])
    for i,j in product(range(4 if len(roles)==1 else 2),range(2)):
        ax=axes[i,j];arm=arms[j];role=roles[0] if len(roles)==1 else roles[i]
        g=base[(base.arm==arm)&(base.role==role)]
        if len(roles)==1:g=g[g.block==i]
        if mode!='full':g=g[g.step>0]
        titled(ax,f'{arm}   ·   '+(f'{role}  /  Block {i}' if len(roles)==1 else names[role]))
        format_ax(ax,arm,'ppl' if mode=='ppl' else 'step',mode!='erg')
        if mode in ('trained','erg'):
            ticks=[2,50,100,150,200] if arm=='SGDM' else [2,20,40,60,80,100]
            ax.set_xticks(ticks,[f'{j}k' for j in ticks])
        if mode=='full':ax.set_ylim(.9,6.92);ax.set_yticks([1,2,3,4,5,6.5])
        elif mode=='erg':ax.set_ylim(-3,91);ax.set_yticks([0,20,40,60,80])
        elif role in ['K','Q']:
            lo=g.alpha_fit.min();hi=g.alpha_fit.max()
            ax.set_ylim(min(1.63,lo-.13),max(2.57,hi+.13))
        else:ax.set_ylim(.94,6.83)
        for seed in range(1340,1345):
            a=g[g.seed==seed].sort_values('step')
            x=a.validation_ppl if mode=='ppl' else a.step/1000
            y=a.erg_abs_gap_fixed if mode=='erg' else a.alpha_fit
            trace(ax,x,y,cs[seed-1340],a.step,False,a.status if mode!='erg' else None,a.k if mode=='full' else None)
        if j==0:ax.set_ylabel('Gap (modes)' if mode=='erg' else 'Sharp MP α')
        if i==(3 if len(roles)==1 else 1):ax.set_xlabel('Validation perplexity' if mode=='ppl' else 'Training step')
    footer(fig,('Dots indicate saved trained states. ' if mode=='erg' else 'The horizontal reference marks α = 2. ')+'The dashed SGDM segment connects 100k and 200k with no intervening weights.',pg)
    save(fig,pdf,pg,('By_seed_'+roles[0]+'.png') if mode=='trained' else None)
def controls(pdf,arm,pg):
    t=arch[arch.arm==arm]
    fig,axes=plt.subplots(4,2,figsize=(12,12.7));fig.subplots_adjust(left=.091,right=.954,top=.765,bottom=.125,wspace=.195,hspace=.5)
    steps=sorted(t.step.unique());xlabels=[f'{int(s):,}' for s in steps]
    header(fig,anames[arm]+'   /   α at all three saved states','Seed 1340 at initialization, minimum validation perplexity and the final step. Positions are equally spaced.',tag='SHAKESPEARE   /   SHARP MP   /   ARCHITECTURE CHECK',labels=['Block '+str(i) for i in range(4)]+['Embedding'])
    for ax,role in zip(axes.flat,names):
        titled(ax,names[role]);format_ax(ax,arm,x='state');ax.set_ylim(.92,6.9);ax.set_yticks([1,2,3,4,5,6.5])
        sub=t[t.role==role]
        for b,g in sub.groupby('block',dropna=False):
            g=g.sort_values('step')
            trace(ax,range(3),g.alpha.where(g.converged),cs[int(b) if pd.notna(b) else 4],flags=g.status,k=g.k)
        ax.set_xticks([0,1,2],xlabels);ax.set_xlim(-.09,2.09)
    for ax in axes[:,0]:ax.set_ylabel('Sharp MP α')
    for ax in axes[-1]:ax.set_xlabel('Saved training step')
    footer(fig,'Open dots mark zero selected tail modes. Triangles mark a fit bound. The horizontal line marks α = 2.',pg)
    save(fig,pdf,pg,'M3_QK.png' if arm=='m3_qk' else None)
with PdfPages(out/'Sharp_MP_all_checkpoints.pdf',metadata={'Title':'Shakespeare | Sharp MP at every saved checkpoint','Author':'Shakespeare spectral analysis'}) as pdf:
    overview(pdf);ppl(pdf);pg=3
    for mode in ['trained','full','ppl','erg']:
        for roles in [['K'],['Q'],['V'],['O'],['MLP_IN'],['MLP_OUT'],['Token','Position']]:
            if mode=='trained' and roles[0] not in ['K','Q']:continue
            detail(pdf,roles,pg,mode);pg+=1
    for arm in anames:controls(pdf,arm,pg);pg+=1

keys=['arm','seed','step']
q=tr[tr.role.isin(['Q','K'])].copy();assert (q.status=='ok').all()
assert (q.groupby(keys).size()==8).all()
q['weighted']=q.alpha*q.k_over_M
agg=q.groupby(keys).agg(total=('weighted','sum'),mass=('k_over_M','sum'),validation_ppl=('validation_ppl','first'),test_ppl=('test_ppl','first'),median_alpha=('alpha','median'),kind=('kind','first')).reset_index()
agg['alpha_k_over_M']=agg.total/agg.mass
agg=agg.drop(columns=['total','mass'])
pp=p[p.arm.isin(arms)]
best=pp.loc[pp.groupby(['arm','seed']).validation_ppl.idxmin()]
agg=agg.merge(best[keys].assign(best_validation=True),how='left',on=keys)
agg['best_validation']=agg.best_validation.eq(True)
assert agg.best_validation.sum()==10
agg.to_csv(src/'KQ_by_checkpoint.csv',index=False)
fig,axes=plt.subplots(2,2,figsize=(11.6,9.3))
fig.subplots_adjust(left=.1,right=.95,top=.758,bottom=.144,wspace=.21,hspace=.47)
header(fig,'Sharp MP at every trained checkpoint','Each seed has one line. Large rings mark its lowest validation perplexity. Each dot uses saved weights.',labels=[f'Seed {k}' for k in range(1340,1345)],large=True)
for j,arm in enumerate(arms):
    for i in range(2):
        ax=axes[i,j];format_ax(ax,arm,alpha=i==0,large=True)
        titled(ax,arm+('   ·   K and Q' if i==0 else '   ·   Validation'),True)
        if j==0:ax.set_ylabel(['Weighted mean α','Perplexity'][i],fontsize=13)
        if i==1:ax.set_xlabel('Training step',fontsize=13,labelpad=6)
        for seed in range(1340,1345):
            t=agg[(agg.arm==arm)&(agg.seed==seed)].sort_values('step')
            c=cs[seed-1340]
            y=t.alpha_k_over_M if not i else t.validation_ppl
            if i==0:
                trace(ax,t.step/1000,y,c,t.step,False)
            else:
                logs=pp[(pp.arm==arm)&(pp.seed==seed)&(pp.step>=2000)].sort_values("step")
                ax.plot(logs.step/1000,logs.validation_ppl,color=c,lw=1.15)
                ax.plot(t.step/1000,y,color=c,ls="",marker="o",ms=4.6,mec="white",mew=.45,zorder=3)
            ax.plot(t.step[t.best_validation]/1000,y[t.best_validation],ls='',marker='o',ms=9.1,mfc='none',mec=c,mew=1.45,zorder=4)
        lo,hi=ax.get_ylim()
        ax.set_ylim(lo-.045*(hi-lo),hi+.04*(hi-lo))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        if not i and not j:ax.set_yticks([2,2.1,2.2,2.3,2.4,2.5])
fig.text(.055,.063,'α uses k/M weights over eight K and Q matrices. The horizontal reference marks α = 2.',fontsize=11.7,color=grey)
fig.text(.055,.03,'SGDM has no saved weights between 100k and 200k. Validation lines use every evaluation from step 2k.',fontsize=11.7,color=grey)
fig.savefig(out/'Sharp_MP_by_seed.png',dpi=190)
plt.close(fig)
