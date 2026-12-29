"""Validation, grouped diagnostics and compact 2302-matrix joins, from grid/."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from source import HERE,D,sources,save
import sys
sys.path.insert(0,str(D/'rank'))
from compare import checks,score
from weightwatcher.WW_sharp_mp import frobenius_erg,sharp_mp_erg

def load_starts():
    # Prefer complete sharded replays when both sharded and unsharded runs exist.
    for name in ['slope','mle','AD','dyadic','drop2','default']:
        paths=sorted(HERE.glob(f'start_{name}_??-of-??.csv.gz'))
        if not paths:paths=list(HERE.glob(f'start_{name}.csv.gz'))
        if paths:
            v=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
            assert len(v)==694 and v.method.eq(name).all() and v.label.is_unique,name
            v['method']='WW_'+name
            yield v

def raw(tail_only=False):
    for f in ([] if tail_only else ['grid','bands']):
        v=pd.read_csv(HERE/(f+'.csv.gz'))
        assert len(v)==694*6
        v['method']='grid_'+v.method
        yield v
    files=sorted(HERE.glob('tail_*.csv.gz'))
    assert len(files)==16
    for path in files:yield pd.read_csv(path)
    if not tail_only:yield from load_starts()

def normalize(tables):
    cols=['label','method','status','alpha','rank','onset','xmin','KS','AD','mu','q','win','edge','near_lo','near_hi']
    for d in tables:
        if not 'edge' in d and 'alpha_edge' in d:
            d['edge']=d[['alpha_edge','weight_edge','onset_edge']].max(axis=1)
        if 'rank_edge' in d:d['edge']=d.rank_edge
        yield d.reindex(columns=cols)

def extended(tail_only=False):
    data,meta=sources()
    df=pd.concat(normalize(raw(tail_only)),ignore_index=True)
    assert len(df)==694*df.method.nunique() and not df.duplicated(['label','method']).any()
    assert set(df.label)==set(data) and df.status.notna().all()
    cache={}
    rows=[]
    for r in df.itertuples():
        if r.status!='ok':continue
        raw_x=data[r.label][::-1]
        x=raw_x[raw_x>raw_x[0]*1e-12]
        k=int(r.rank)
        assert 0<=k<=len(raw_x)
        if r.method.startswith('Slope_'):
            on=r.xmin
            threshold=max(on,r.mu*(1+np.sqrt(r.q))**2)
        elif r.method.startswith('MLE_'):
            on=threshold=x[k-1]
        else:
            on=r.onset
            threshold=x[k-1] if 0<k<=len(x) else np.nan
        key=(r.label,threshold)
        if key not in cache:cache[key]=checks(x,threshold)
        c=cache[key]
        old=frobenius_erg(raw_x,k)['ERG_gap_old']
        new=sharp_mp_erg(raw_x,r.alpha,on,k)['ERG_gap']
        rows.append(dict(label=r.label,method=r.method,origin=on,old_gap=old,new_gap=new,
            energy=raw_x[:k].sum()/raw_x.sum(),residual_F=np.sqrt(raw_x[k:].sum()/raw_x.sum()),
            **c,**score(r.alpha,c['h'],x,threshold)))
    df=df.merge(pd.DataFrame(rows),how='left',on=['label','method'],validate='one_to_one')
    assert np.allclose((df.energy+df.residual_F**2).dropna(),1.)
    meta=pd.DataFrame(list(meta.values()))
    df=df.merge(meta,on='label',validate='many_to_one')
    for name,part in [('MLE','MLE_'),('Slope','Slope_'),('grid','grid_'),('WW','WW_')]:
        tab=df[df.method.str.startswith(part)]
        if not len(tab):continue
        for k,chunk in enumerate([tab[tab.method.isin(labels)] for labels in np.array_split(tab.method.unique(),int(np.ceil(tab.method.nunique()/3)))],1):
            fields='label method status alpha rank origin threshold h old_gap new_gap energy residual_F alpha_order alpha_ccdf alpha_pdf logrank_rmse logpdf_rmse alpha_logccdf_rmse cond_KS cond_AD'.split()
            save(chunk[fields],f'diagnostics_{name}_{k}')
    cohorts=[('additional',df[df.kind=='real']),('real20',df[(df.kind=='real')&(df.m>=20)]),
             ('tiny',df[(df.kind=='real')&(df.m<20)]),('controls20',df[(df.kind=='null')&(df.m>=20)]),
             *df[df.m>=20].groupby('group')]
    records=[]
    for g,d in cohorts:
        for name,y in d.groupby('method'):
            z=y[y.status=='ok']
            records.append(dict(cohort=g,method=name,N=len(y),ok=len(z),below2=(z.alpha<2).sum(),
                near2=(abs(z.alpha-2)<=.10000000001).sum(),edge=z.edge.sum(min_count=1),comparisons=z.win.count(),
                PL_wins=z.win.sum(min_count=1),alpha=z.alpha.dropna().median(),k_fraction=(z['rank']/z.m).dropna().median(),
                k_lt_2=(z['rank']<2).sum(),k_above_resolved=(z['rank']>z.resolved).sum(),energy=z.energy.dropna().median(),
                residual_F=z.residual_F.dropna().median(),valid_new=z.new_gap.count(),abs_gap=z.new_gap.abs().dropna().median(),
                logrank_n=z.alpha_order.count(),alpha_logccdf_rmse=z.alpha_logccdf_rmse.dropna().median(),
                KS=z.KS.dropna().median(),AD=z.AD.dropna().median(),cond_KS=z.cond_KS.dropna().median(),cond_AD=z.cond_AD.dropna().median()))
    result=pd.DataFrame(records)
    result.to_csv(HERE/'extended_groups.csv',index=False,float_format='%.9g')
    print('Extension',df.label.nunique(),df.method.nunique(),len(df),flush=True)
    return df

def old_tables(tail_only=False):
    files=sorted((D/'tail/out').glob('*.csv.gz'))
    assert len(files)==16
    for path in files:
        v=pd.read_csv(path)
        yield v[v.suite=='real'].copy()
    if tail_only:return
    for path in sorted((D/'out').glob('matrices_*.csv')):
        v=pd.read_csv(path).rename(columns={'full_AD':'AD','full_KS':'KS'})
        v['status']=np.where(v.alpha.notna(),'ok','unsupported')
        v['method']='grid_'+v.rule
        v['rank']=v.k.round()
        v['edge']=v.all_edges.astype(int)
        yield v
    v=pd.read_csv(D/'logbands/fits.csv.gz')
    v=v[v.method!='AD'].copy().rename(columns={'full_AD':'AD','full_KS':'KS'})
    v['status']='ok';v['rank']=v.k.round();v['method']='grid_'+v.method
    yield v

def combined(extra,tail_only=False):
    # Sensor-independent cross-cohort outputs. The prefix rank determines the exact truncated-SVD error.
    import run
    x_add,metadata=sources()
    data={**run.inputs('test'),**run.inputs('extra'),**{k:x for k,x in x_add.items() if metadata[k]['kind']=='real'}}
    x=pd.concat(normalize(old_tables(tail_only)),ignore_index=True)
    expected=16 if tail_only else 25
    assert len(x)==1768*expected
    cut=extra[(extra.kind=='real')&extra.method.isin(x.method.unique())]
    combined=pd.concat([x,cut[x.columns]],ignore_index=True)
    assert len(combined)==2302*expected and not combined.duplicated(['label','method']).any()
    assert combined.label.nunique()==len(data)==2302
    manifest=pd.concat([pd.read_csv(D/(p+'.csv')) for p in ['atlas','extra']]+[pd.read_csv(HERE/'manifest.csv').query("kind=='real'")],ignore_index=True)
    manifest=manifest[['label','group','seed','stage','step','role','m','n','digest']].copy()
    manifest['family']=manifest.group.str.replace('Muon-.*','Muon',regex=True)
    assert manifest.label.is_unique and manifest.digest.is_unique
    manifest['resolved']=[int((data[k]>1.e-12*data[k][-1]).sum()) for k in manifest.label]
    manifest['stage']=manifest.stage.fillna('final')
    save(manifest,'all_labels')
    table=combined.merge(manifest,on='label',validate='many_to_one')
    errors={name:np.sqrt(np.r_[np.cumsum(x)[::-1],0.]/x.sum()) for name,x in data.items()}
    table['residual_F']=[errors[label][int(k)] if np.isfinite(k) else np.nan for label,k in zip(table.label,table['rank'])]
    assert np.allclose(cut.residual_F,table.iloc[len(x):].residual_F,equal_nan=True,atol=1e-10)
    table['k_frac']=table['rank']/table.m
    for prefix in ['MLE','Slope','grid']:
        h=table[table.method.str.startswith(prefix+'_')]
        if not len(h):continue
        for key in ['alpha','rank','residual_F']:
            wide=h.pivot(index='label',columns='method',values=key).reset_index()
            save(wide,f'all_{prefix}_{key}')
    small=table[table.m<20]
    large=table[table.m>=20]
    rows=[]
    for tag,d in [('all',table),('tiny',small),('at_least_20',large),('KQ',large[large.role.isin(['K','Q'])]),*large.groupby('family')]:
        for method,g in d.groupby('method'):
            v=g[g.status=='ok']
            rows.append(dict(cohort=tag,method=method,N=len(g),ok=len(v),below2=(v.alpha<2).sum(),
                within_01=(abs(v.alpha-2)<=.10000000001).sum(),within_025=(abs(v.alpha-2)<=.25000000001).sum(),
                alpha_median=v.alpha.dropna().median(),rank_fraction_median=v.k_frac.dropna().median(),F_error_median=v.residual_F.dropna().median(),
                rank_lt_2=(v['rank']<2).sum(),rank_above_resolved=(v['rank']>v.resolved).sum(),KS_median=v.KS.dropna().median(),AD_median=v.AD.dropna().median()))
    report=pd.DataFrame(rows)
    report.to_csv(HERE/'all_groups.csv',index=False,float_format='%.9g')
    print(report.query("cohort=='at_least_20'").round(4).to_string(index=False))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--combine',action='store_true')
    parser.add_argument('--tail-only',action='store_true')
    args=parser.parse_args()
    data=extended(args.tail_only)
    if args.combine:combined(data,args.tail_only)
