"""Assemble matrix results without counting alternate numerical copies or tiny classifiers twice."""
from pathlib import Path
import pandas as pd
import numpy as np
import sys
from panel import ratios
R=Path('dyadic/out')
def combine():
    frames=[]
    for part,files in [('atlas',['screen_square','screen_rect','screen_large']),('extra',list(map(str,ratios())))]:
        m=pd.read_csv('dyadic/'+part+'.csv')
        m=m[['label','group','role','n','m','stage','seed','step','block','near_zero','zeros']].rename(columns={'n':'width','m':'length'})
        d=pd.concat([pd.read_csv(R/(f+'.csv')) for f in files])
        assert len(d)==6*len(m) and set(m.label)==set(d.label) and not d.duplicated(['label','rule']).any()
        d=d.merge(m,on='label',validate='many_to_one')
        assert (d.n==d.length).all()
        d['cohort']=part
        frames.append(d)
    z=pd.concat(frames,ignore_index=True)
    z['family']=z.group.str.replace('Muon-.*','Muon',regex=True)
    z['panel']=np.where(z.n<20,'10-mode classifiers',z.family)
    z['near_span']=z.near_hi-z.near_lo
    z['comparable']=(z.alt!='unsupported')&z.alpha.notna()
    z['interior']=(z.comparable&(z.win==1)&(z.alpha_edge==0)&(z.fraction_edge==0)&(z.scale_edge==0)&(z.ratio>1)&(z.ratio<20))
    z['all_edges']=((z.alpha_edge==1)|(z.fraction_edge==1)|(z.scale_edge==1)|(z.ratio==1)|(z.ratio==20))
    assert z.label.nunique()==1768
    for key,group in z.groupby('rule'):
        group.to_csv(R/f'matrices_{key}.csv',index=False,float_format='%.10g')
    groups=[];comp=[]
    for label,sub in [('all',z),('at_least_20',z[z.n>=20]),('atlas',z[z.cohort=='atlas']),('resolved_input',z[(z.n>=20)&(z.near_zero==0)]),*z.groupby('panel')]:
        for rule,d in sub.groupby('rule'):
            groups.append(dict(group=label,rule=rule,rows=len(d),finite=d.alpha.count(),comparable=d.comparable.sum(),raw_PL_wins=d.loc[d.comparable,'win'].sum(),alpha_edge=d.alpha_edge.sum(),
                       fraction_edge=d.fraction_edge.sum(),ratio_edge=((d.ratio==1)|(d.ratio==20)).sum(),scale_edge=d.scale_edge.sum(),
                       wins_interior=d.interior.sum(),wide_profile=(d.near_span>=1.).sum(),median_KS=d.full_KS.median(),median_AD=d.full_AD.median()))
        for left,right in [('dyadic','drop2'),('dyadic','AD'),('dyadic','joint'),('drop2','AD'),('weighted','AD')]:
            u=sub[sub.rule==left].set_index('label')
            v=sub[sub.rule==right].set_index('label')
            a=(u.alpha-v.alpha).abs()
            b=np.abs(np.log2(u.onset/v.onset))
            comp.append(dict(group=label,first=left,second=right,paired=a.count(),median_abs_change=a.median(),
                             alpha_move_ge1=(a>=1).sum(),onset_factor_ge2=(b>=1).sum(),both_comparable=(u.comparable&v.comparable).sum(),family_flip=((u.win!=v.win)&u.comparable&v.comparable).sum()))
    pd.DataFrame(groups).to_csv(R/'groups.csv',index=False)
    pd.DataFrame(comp).to_csv(R/'changes.csv',index=False)
    return z
if __name__=='__main__':
    z=combine()
    print(z.groupby('family').label.nunique())
    print(pd.read_csv(R/'groups.csv').query("group=='at_least_20'").to_string(index=False))
    print(pd.read_csv(R/'changes.csv').query("group=='at_least_20'").to_string(index=False))
