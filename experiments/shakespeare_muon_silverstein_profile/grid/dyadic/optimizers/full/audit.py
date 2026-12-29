"""Verify GitHub run 50219674382, extract split solver tables and compare the two TRF passes."""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
SOLVERS=['trf','dogbox','lbfgsb']
CENTER=['alpha0','fraction0','scale0','ratio0']
P=['p_alpha','p_mass','p_logscale','p_logonset']
K=['label','method']
KEY=K+['solver']

def read(f,**kw):
    return pd.read_csv(f,float_precision='round_trip',low_memory=False,keep_default_na=False,na_values=['','nan','NaN'],**kw)
def save(out,frame):
    frame.to_csv(out,index=False,float_format='%.12g',
                 compression={'method':'gzip','mtime':0} if out.suffix=='.gz' else None)
    assert out.stat().st_size<420000
def check(path,record):
    buf=path.read_bytes()
    assert len(buf)==record['bytes'] and hashlib.sha256(buf).hexdigest()==record['sha256'],path
    z=zipfile.ZipFile(io.BytesIO(buf))
    assert z.testzip() is None
    return z
def conf(df):
    assert len(df)==28440 and not df.duplicated(KEY).any()
    assert df.label.nunique()==1896 and set(df.solver)==set(SOLVERS)
    assert set(df.method)=={'AD','drop2','dyadic','slope','mle'}
    g=df.groupby(K)
    assert g.ngroups==9480 and g.size().eq(3).all()
    assert g[P+CENTER+['n','fit_rank']].nunique(dropna=False).to_numpy().max()==1
    assert df[P].notna().sum(axis=1).isin([0,4]).all()
    assert df.p_alpha.notna().sum()==3*8698
    assert df.status.eq('ok').equals(df.alpha.notna())
    ok=df[df.status=='ok']
    assert np.allclose(ok.cost,ok.raw_cost)
    assert np.array_equal(ok['rank'],np.rint(ok.fit_rank*ok.raw_final_mass))

def prep(archive,source):
    with check(archive,source.loc['paired-starts-and-solvers']) as z:
        assert len(z.namelist())==42
        for solver in SOLVERS:
            for i in range(8):
                name=f'{solver}-{i:02}.csv.gz'
                data=z.read('optimizers/'+name)
                assert len(data)<420000
                (HERE/name).write_bytes(data)
        for name in ['stability.csv','performance.csv','matched.csv','muon.csv']:
            (HERE/name).write_bytes(z.read('optimizers/'+name))
        x=read(io.BytesIO(z.read('optimizers/spreads.csv.gz')),compression='gzip')
        assert len(x)==9480 and not x.duplicated(K).any()
        for j in range(4):
            save(HERE/f'spreads-{j}.csv.gz',x.iloc[j*2370:(j+1)*2370])
        d=pd.concat([read(p) for s in SOLVERS for p in sorted(HERE.glob(s+'-*.csv.gz'))],ignore_index=True)
        conf(d)
        refs=pd.concat([read(io.BytesIO(z.read(k)),compression='gzip') for k in z.namelist() if k.startswith('starts/starts_')],ignore_index=True)
        assert len(refs)==11376 and not refs.duplicated(K).any()
        assert x.groupby('cohort').size().to_dict()==dict(trained=8085,tiny=755,mid=240,rnd=240,null=160)
        return d,refs

def raw_data(folder,source):
    runs=[];solvers=[]
    for i in range(16):
        stem='study-fit%02d'%i
        with check(folder/(stem+'.zip'),source.loc[stem]) as z:
            a=read(z.open('run-%02d-of-16.csv'%i))
            b=read(z.open('run-all-%02d-of-16.csv'%i))
            a['start_shard']=i
            b['solver_shard']=i
            runs.append(a);solvers.append(b)
    runs=pd.concat(runs,ignore_index=True)
    solvers=pd.concat(solvers,ignore_index=True)
    conf(solvers)
    assert len(runs)==11376 and not runs.duplicated(K).any()
    return solvers,runs

def match_archive(a,b,keys):
    a=a.set_index(keys).sort_index()
    b=b.set_index(keys).sort_index()
    assert a.index.equals(b.index)
    assert a.status.equals(b.status)
    for c in ['alpha','rank','xmin','onset','cost','tail_KS','KS','AD']+CENTER:
        assert np.allclose(a[c],b[c],atol=1e-12,rtol=1e-10,equal_nan=True),c

def crosscheck(d,r):
    a=d[d.solver=='trf']
    q=a.merge(r,on=K,suffixes=('','_start'),validate='one_to_one')
    assert len(q)==9480
    if 'start_shard' in q:
        q['same_shard']=q.start_shard.eq(q.solver_shard)
    q['both_ok']=q.status.eq('ok')&q.status_start.eq('ok')
    q['status_change']=q.status!=q.status_start
    q['center_change']=False
    for c in CENTER:
        q['center_change']|=~np.isclose(q[c],q[c+'_start'],rtol=1e-10,atol=1e-12,equal_nan=True)
    for c in ['alpha','rank','onset','tail_KS','KS']:
        q['abs_delta_'+c]=(q[c]-q[c+'_start']).abs()
    q['changed_rank']=q.abs_delta_rank.gt(0)
    q['changed_alpha']=q.abs_delta_alpha.gt(1.e-6)
    q['big_alpha']=q.abs_delta_alpha.ge(1.)
    q['trained']=~q.label.str.startswith(('mid:','rnd:'))&q.n.ge(20)
    changes=q.status_change|q.changed_rank|q.changed_alpha|q.center_change
    keep=K+['family','status','status_start','center_change','alpha','alpha_start','rank','rank_start',
            'onset','onset_start','alpha0','alpha0_start','abs_delta_alpha','abs_delta_rank']
    if 'same_shard' in q:
        keep+=['start_shard','solver_shard']
    save(HERE/'trf_differences.csv.gz',q.loc[changes,keep].sort_values('abs_delta_alpha',ascending=False))
    gr=[('all',q),('trained',q[q.trained]),*q.groupby('method')]
    if 'same_shard' in q:
        gr.extend([('same_shard',q[q.same_shard]),('different_shard',q[~q.same_shard])])
    rows=[]
    for tag,z in gr:
        rows.append(dict(group=tag,attempts=len(z),both_accepted=z.both_ok.sum(),different_status=z.status_change.sum(),
                         changed_initial_vector=z.center_change.sum(),changed_alpha_gt_1e6=z.changed_alpha.sum(),
                         alpha_ge_1=z.big_alpha.sum(),rank_changed=z.changed_rank.sum(),max_delta_rank=z.abs_delta_rank.max(),
                         max_delta_alpha=z.abs_delta_alpha.max()))
    summary=pd.DataFrame(rows).rename(columns={'changed_alpha_gt_1e6':'alpha_change_above_one_millionth'})
    save(HERE/'trf_replay.csv',summary)
    print(summary.round(5).to_string(index=False))

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('combined',type=Path)
    arg.add_argument('--shards',type=Path,help='directory containing all 16 original study-fitNN.zip files')
    v=arg.parse_args()
    refs=read(HERE/'archive.csv').set_index('name')
    d,b=prep(v.combined,refs)
    if v.shards:
        original,starts=raw_data(v.shards,refs)
        match_archive(d,original,KEY)
        match_archive(b,starts,K)
        d,b=original,starts
    crosscheck(d,b)
