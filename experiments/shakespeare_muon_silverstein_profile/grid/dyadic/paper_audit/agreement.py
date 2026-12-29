"""Descriptive threshold sensitivity on the same 108 common spectra, no re-selection."""
from pathlib import Path
from itertools import combinations
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser()
    p.add_argument('results',type=Path)
    out=p.parse_args().results
    obs=pd.read_csv(out/'all_attempts.csv',float_precision='round_trip')
    methods=['Thamm_MLE','Slope_MP','Silverstein']
    obs=obs[obs.matched]
    assert obs.groupby('id').size().eq(3).all() and obs.status.eq('ok').all()
    fits={method:obs[obs.method==method].set_index('id').sort_index() for method in methods}
    rows=[];detail=[]
    for left,right in combinations(methods,2):
        a,b=fits[left],fits[right]
        assert a.index.equals(b.index) and (a.input_sha256==b.input_sha256).all()
        z=a[['group','seed','run','step','block','role']].copy()
        z['left']=left
        z['right']=right
        for col in ['alpha','k_test','k_keep','cutoff']:
            z['left_'+col]=a[col]
            z['right_'+col]=b[col]
            z['abs_'+col]=(a[col]-b[col]).abs()
        z['cutoff_factor']=np.maximum(a.cutoff/b.cutoff,b.cutoff/a.cutoff)
        detail.append(z)
        for g,q in [('All',z),*z.groupby('group')]:
            for delta in [.05,.1,.2]:
                near=q[q.abs_alpha<=delta]
                for ranks in [5,10,20]:
                    rows.append(dict(group=g,left=left,right=right,alpha_tolerance=delta,rank_difference=ranks,
                        matched=len(q),near=len(near),test_split=int(near.abs_k_test.ge(ranks).sum()),
                        keep_split=int(near.abs_k_keep.ge(ranks).sum()),median_test_diff=q.abs_k_test.median(),
                        median_keep_diff=q.abs_k_keep.median(),median_test_cutoff_factor=q.cutoff_factor.median()))
    results=pd.DataFrame(rows)
    results.to_csv(out/'agreement.csv',index=False,float_format='%.12g')
    pd.concat(detail).to_csv(out/'agreement_details.csv',float_format='%.12g')
    z=detail[-1]
    print(results.query("alpha_tolerance==.1 and rank_difference==10 and left=='Slope_MP'").to_string(index=False))
    colors={'AdamW':'#205eaa','SGDM':'#007865','Muon':'#be4b15'}
    marks={'AdamW':'o','SGDM':'s','Muon':'^'}
    fig,axes=plt.subplots(1,2,figsize=(9.6,4.6),sharey=True)
    for ax,key,name in zip(axes,['abs_k_test','abs_k_keep'],['Modes in the KS test','Modes kept for reconstruction']):
        ax.axvline(.1,color='#6b7580',ls='--',lw=.8)
        ax.axhline(10,color='#6b7580',ls='--',lw=.8)
        ax.fill_between([.001,.1],10,106,color='#e9eff4',zorder=-3)
        for group,color in colors.items():
            subset=z[z.group==group]
            ax.scatter(subset.abs_alpha,subset[key],s=22,marker=marks[group],color=color,alpha=.78,
                       linewidths=.35,edgecolors='white',label=f'{group}  ({len(subset)})')
        ax.set_xscale('log')
        ax.set_xlim(.001,8)
        ax.set_xticks([.001,.01,.1,1,5],['0.001','0.01','0.1','1','5'])
        ax.set_ylim(-3,106)
        ax.set_xlabel('Absolute difference in α')
        ax.set_title(name,fontsize=11,loc='left',pad=8,fontweight='bold')
        ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='y',lw=.5,alpha=.24)
        ax.tick_params(labelsize=9)
    axes[0].set_ylabel('Absolute difference in mode count')
    for ax,key in zip(axes,['abs_k_test','abs_k_keep']):
        n=z.abs_alpha.le(.1)
        ax.text(.0014,96,f'{int((n & z[key].ge(10)).sum())} of {int(n.sum())}',fontsize=10,fontweight='bold')
    handles,labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.05),frameon=False,ncol=3,fontsize=9)
    fig.suptitle('Slope MP and Silverstein on validation-selected Shakespeare keys and queries',
                 x=.065,y=.976,ha='left',fontsize=13,fontweight='bold')
    fig.text(.065,.03,'Shading marks α differences of at most 0.1 and mode counts differing by at least 10. Each point is one matched matrix.',
             fontsize=8.6,color='#34424f')
    fig.subplots_adjust(left=.085,right=.975,top=.83,bottom=.25,wspace=.125)
    assert z.abs_alpha.min()>=.001 and z.abs_alpha.max()<=8
    fig.savefig(out/'agreement.png',dpi=180)
    plt.close(fig)
if __name__=='__main__':
    main()
