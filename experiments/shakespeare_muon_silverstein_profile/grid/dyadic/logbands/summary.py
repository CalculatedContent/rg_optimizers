"""Matched design summaries. Run from grid with python dyadic/logbands/summary.py."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
def save(rows,name):
    pd.DataFrame(rows).to_csv(HERE/(name+'.csv'),float_format='%.8g',index=False)

def controls(df):
    assert len(df)==128*4 and not df.duplicated(['label','method']).any()
    null=df[df.true_alpha.isna()]
    save(null.groupby(['kind','method']).agg(simulations=('label','size'),PL_wins=('win','sum')).reset_index(),'nulls')
    pos=df[df.true_alpha.notna()].copy()
    pos['APE']=100*abs(pos.onset/pos.true_onset-1)
    pos['AE']=abs(pos.alpha-pos.true_alpha)
    pos['AE_k']=abs(pos.k-pos.true_k)
    pos['hit']=(pos.APE<=25)
    pos['alpha_hit']=(pos.AE<=.25)
    pos['joint_hit']=pos.hit & pos.alpha_hit & (pos.AE_k<=4)
    rng=np.random.default_rng(36551)
    records=[]
    for suite,sub in pos.groupby('suite'):
        for design,g in [('all',sub),*sub.groupby('kind')]:
            a=g.pivot(index=['kind','rep'],columns='method',values='APE').sort_index()
            ng=len(a)
            assert ng in (16,48) and a.notna().all().all()
            indices=np.hstack([rng.integers(i,i+16,(10000,16)) for i in range(0,ng,16)])
            for method,d in g.groupby('method'):
                delta=(a[method]-a['AD']).to_numpy()
                lo,hi=np.quantile(delta[indices].mean(axis=1),[.025,.975])
                records.append(dict(suite=suite,design=design,method=method,pairs=ng,mean_APE=d.APE.mean(),
                    median_APE=d.APE.median(),cutoff_hits=d.hit.sum(),alpha_hits=d.alpha_hit.sum(),
                    joint_hits=d.joint_hit.sum(),alpha_MAE=d.AE.mean(),k_MAE=d.AE_k.mean(),
                    PL_wins=d.win.sum(),test_KS=d.test_KS.mean(),test_AD=d.test_AD.mean(),
                    mean_delta=delta.mean(),low=lo,high=hi))
    save(records,'recovery')
    print(pd.DataFrame(records).query("design=='all'").round(4).to_string(index=False))

def field(df):
    assert len(df)==1768*4 and not df.duplicated(['label','method']).any()
    meta=pd.concat([pd.read_csv(HERE.parent/(n+'.csv'),usecols=['label','group','role','m','n','near_zero']) for n in ['atlas','extra']],ignore_index=True)
    meta['family']=meta.group.str.replace('Muon-.*','Muon',regex=True)
    merged=df.merge(meta,on='label',validate='many_to_one')
    assert len(merged)==len(df)
    full=merged[merged.m>=20]
    groups=[('all',merged),('10-mode',merged[merged.m<20]),('at_least_20',full),('KQ',full[full.role.isin(['K','Q'])]),
            ('other',full[~full.role.isin(['K','Q'])]),('near_zero',full[full.near_zero>0]),*full.groupby('family')]
    records=[]; changes=[]
    for group,g in groups:
        for method,r in g.groupby('method'):
            records.append(dict(group=group,method=method,rows=len(r),PL_wins=r.win.sum(),
                interior_wins=((r.win==1)&(r.edge==0)).sum(),boundary=r.edge.sum(),
                alpha_median=r.alpha.median(),within_025_of_2=(abs(r.alpha-2)<=.25).sum(),
                broad=(r.near_hi-r.near_lo>=1).sum(),median_KS=r.full_KS.median(),median_AD=r.full_AD.median(),
                spectra_with_empty=(r.empty_finite>0).sum(),median_band_share=(r.band_loss/r.score).median()))
        for key,ref in [('log_sqrt2','AD'),('log_2','AD'),('log_4','AD'),('log_sqrt2','log_4')]:
            p=g[g.method==key].set_index('label')
            q=g[g.method==ref].set_index('label')
            ratio=abs(np.log2(p.onset/q.onset))
            changes.append(dict(group=group,method=key,reference=ref,rows=len(p),delta_alpha_ge1=(abs(p.alpha-q.alpha)>=1).sum(),
                          factor_two=(ratio>=1).sum(),median_abs_log2_change=ratio.median(),family_flip=(p.win!=q.win).sum()))
    save(records,'groups')
    save(changes,'sensitivity')
    print(pd.DataFrame(changes).query("group in ('at_least_20','KQ')").round(4).to_string(index=False))
    print(df[df.label=='K1'].round(6).to_string(index=False))

def check_baseline(df,ct):
    for files,x in [('matrices_AD.csv',df),('screen_controls.csv',ct)]:
        f=HERE.parent/'out'/files
        if not f.exists(): continue
        ref=pd.read_csv(f).query("rule=='AD'").set_index('label').sort_index()
        z=x[x.method=='AD'].set_index('label').sort_index()
        assert z.index.equals(ref.index)
        for key in ['alpha','onset','k','scale','full_AD','full_KS']:
            np.testing.assert_allclose(z[key],ref[key],rtol=1e-7,atol=1e-10)
        print('AD reference verified',len(z))

if __name__=='__main__':
    field_data=pd.read_csv(HERE/'fits.csv.gz')
    synthetic=pd.read_csv(HERE/'controls.csv.gz')
    controls(synthetic)
    field(field_data)
    check_baseline(field_data,synthetic)
