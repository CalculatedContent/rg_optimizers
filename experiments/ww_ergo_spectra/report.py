"""Check every stored spectrum against the inventory, then join only matching trap rows."""
import csv, gzip, hashlib, json, math, os, re, sys
from pathlib import Path
import pandas as pd
import numpy as np
from spectra import ck, planned, splitrows, vectors, group
from plots import draw

def inventory():
    full=planned()+vectors()
    for sp in splitrows():
        full.append({k:sp[k] for k in ('name','shard','kind','role','block','M','N','expert','lo','hi','key','sha256')})
    expected={m['name']:m for m in full}
    assert len(full)==len(expected)==33471
    return expected

def verify_record(r,m):
    assert r['revision']==ck.REV and r['ww_sha']==ck.WW_SHA
    assert all(r[k]==m[k] for k in ('name','role','kind','shard','block','lo','hi'))
    assert re.fullmatch(r'[a-f0-9]{64}', r['sha256'])
    if r['kind']=='vector':
        assert r['length']==m['shape'][0]
        assert math.isfinite(r['L2']) and r['L2']>=0
        return
    assert all(r[k]==m[k] for k in ('M','N','expert','key'))
    assert r['M']==r['num_evals'] and 0<r['lambda_max']<=r['norm']*(1+1e-10)
    if r['kind']=='split': assert r['sha256']==m['sha256']
    for p in ['mle','slope']:
        status=r[p+'_status']
        assert status in ('success','failed')
        if status=='failed':
            assert r[p+'_alpha'] is None and r[p+'_reason']
        else:
            assert np.isfinite(r[p+'_alpha']) and r[p+'_alpha']>1
            assert 0<r[p+'_k']<=r['M'] and r[p+'_xmin']>0

def collect(source,expected):
    records={}
    for journal in sorted(source.rglob('g*-w*.jsonl')):
        with journal.with_suffix('.bin').open('rb') as stream, journal.open() as f:
            for line in f:
                r=json.loads(line)
                name=r['name']
                assert name not in records, name
                m=expected[name]
                verify_record(r,m)
                assert journal.stem.startswith(f'g{group(m):03d}-'),name
                if r['kind']!='vector':
                    assert r['spectrum_file']==journal.with_suffix('.bin').name
                    stream.seek(r['spectrum_offset'])
                    buf=stream.read(8*r['M'])
                    assert hashlib.sha256(buf).hexdigest()==r['spectrum_sha256']
                    x=np.frombuffer(buf,'<f8')
                    assert len(x)==r['M'] and np.all(np.diff(x)>=0) and x[0]>=0
                    assert math.isclose(x.sum(),r['trace_checked'],rel_tol=1e-9)
                    assert x[-1]==r['lambda_max'] and math.isclose(x.sum(),r['norm'],rel_tol=1e-12)
                records[name]=r
    return records

def join(rows,trapdir):
    sources=list(trapdir.rglob('matrices.csv')) if trapdir.exists() else []
    assert len(sources)<=1
    if sources:
        with sources[0].open() as f: traps=list(csv.DictReader(f))
        assert len(traps)==len({r['name'] for r in traps})==32832
    else:
        traps=splitrows()
    for t in traps:
        if t['status']!='measured': continue
        r=rows[t['name']]
        assert r['sha256']==t['sha256'],t['name']
        assert r['kind']==t['kind'] and r['role']==t['role']
        assert all(int(t[k])==r[k] for k in ('M','N','shard','lo','hi'))
        assert int(t['num_traps'])==int(t['rand_num_spikes'])>=0
        r['num_traps']=int(t['num_traps'])
        for k in ('seed','rand_distance','rand_bulk_max','rand_W_scale','max_rand_eval','trap_threshold','source_run'):
            r['trap_'+k]=t.get(k,'')
        if t.get('estimator')=='WWFit' and t.get('alpha') and float(t['alpha'])>1:
            r['native_mle_alpha']=float(t['alpha'])
            if r['mle_status']=='success':
                r['mle_alpha_delta']=r['mle_alpha']-float(t['alpha'])

def summarize(records,out):
    ordered=sorted(records.values(),key=lambda r:(r['shard'],r['name']))
    v=pd.DataFrame([r for r in ordered if r['kind']=='vector'])
    df=pd.DataFrame([r for r in ordered if r['kind']!='vector'])
    assert len(v)==639 and len(df)==32832 and df.shard.nunique()==65
    assert df.kind.value_counts().to_dict()=={'weight':32577,'scale':63,'split':192}
    assert df.role.isin(['ed','eu']).sum()==32256
    for field in ('block','expert','num_traps','mle_k','slope_k'):
        df[field]=df[field].astype('Int64')
    first='shard block name role expert kind M N mle_alpha slope_alpha num_traps mle_k slope_k mle_status slope_status mle_reason slope_reason'.split()
    df=df[first+[k for k in df if k not in first]]
    df.to_csv(out/'ERGO_fits.csv',index=False)
    v['block']=v.block.astype('Int64')
    v.to_csv(out/'ERGO_vectors.csv',index=False)
    failed=df[(df.mle_status!='success')|(df.slope_status!='success')]
    failed.to_csv(out/'fit_failures.csv',index=False)
    df[df.num_traps.isna()][first].to_csv(out/'pending_traps.csv',index=False)
    df[df.num_traps.fillna(0)>0].sort_values('num_traps',ascending=False).to_csv(out/'positive.csv',index=False)
    w=df[df.kind=='weight']
    joined=w.num_traps.count()
    paired=w.dropna(subset=['mle_alpha','slope_alpha'])
    summaries=[]
    for fields,fname in [(['kind','role'],'by_role'),(['kind','block','role'],'by_block')]:
        for keys,z in df.groupby(fields,dropna=False,sort=False):
            p=z.dropna(subset=['slope_alpha','mle_alpha'])
            both=z.dropna(subset=['slope_alpha','num_traps'])
            summaries.append(dict(zip(fields,keys),n=len(z),mle=z.mle_alpha.count(),slope=z.slope_alpha.count(),
                paired=len(p),paired_median_mle=p.mle_alpha.median(),paired_median_slope=p.slope_alpha.median(),
                traps_checked=z.num_traps.count(),trap_positive=(z.num_traps>0).sum() if z.num_traps.count() else None,
                traps_and_slope=len(both),slope_lt2=(both.slope_alpha<2).sum() if len(both) else None,
                slope_lt2_and_positive=((both.slope_alpha<2)&(both.num_traps>0)).sum() if len(both) else None))
        pd.DataFrame(summaries).to_csv(out/(fname+'.csv'),index=False)
        summaries=[]
    stats=dict(weights=len(w),routed=32256,blocks=64,shards=65,scales=63,vectors=len(v),split=192,
               weights_mle=int(w.mle_alpha.count()),weights_slope=int(w.slope_alpha.count()),weights_paired=len(paired),
               weights_traps=int(joined),all_traps=int(df.num_traps.count()),
               all_fit_exceptions=len(failed),ww_commit=ck.WW_SHA,checkpoint=ck.REV,
               spectral_run=os.getenv('FIT_RUN') or os.getenv('GITHUB_RUN_ID'),trap_run=50723563636)
    (out/'coverage.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(stats,indent=2))
    draw(df,out)
    txt=['# ERGO paired power-law analysis','',
        f'Checked all {len(w):,} weight spectra across 64 blocks and 65 shards. These include 32,256 individual expert projections. The report separately lists 63 scale tables, 192 K/Q/V slices and 639 vectors.','',
        f'WeightWatcher returned {w.mle_alpha.count():,} valid MLE fits, {w.slope_alpha.count():,} valid Slope_MP fits and {len(paired):,} matched pairs for the weights. Failed fits remain blank. See [fit exceptions](fit_failures.csv).','',
        f'Trap counts matched by name, byte range and SHA-256 cover {joined:,} of 32,577 weights. Missing trap measurements remain blank. Each stored matrix has one trap permutation when available.','',
        '![Layer view](ERGO_Alpha.png)','',
        '[Full PDF](ERGO_Alpha.pdf) · [Matrix results](ERGO_fits.csv) · [Vector statistics](ERGO_vectors.csv) · [By block](by_block.csv) · [By role](by_role.csv) · [Coverage](coverage.json)','',
        'The spectral run uses the squared singular values of the original weights, calculated in float64 via the smaller Gram matrix. K and Q reuse the original WeightWatcher spectra. Each estimator selects its own tail. The new ERG gap uses the Slope_MP onset. Positive means the ERG rank exceeds the estimated tail count. The correlation-trap count comes from a separate randomized spectrum.','',
        f'WeightWatcher 0.9.3 commit `{ck.WW_SHA}`. Amazon-FMR/Ergo-bf16 revision `{ck.REV}`.']
    (out/'README.md').write_text('\n'.join(txt)+'\n')
    if os.getenv('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f: f.write('\n'.join(txt[:7])+'\n')
    return stats

def main(src,trapdir,out):
    out.mkdir(exist_ok=True,parents=True)
    expected=inventory()
    records=collect(src,expected)
    missing=[dict(name=m['name'],kind=m['kind'],shard=m['shard'],group=group(m))
             for n,m in expected.items() if n not in records]
    pd.DataFrame(missing,columns=['name','kind','shard','group']).to_csv(out/'missing.csv',index=False)
    if missing: raise RuntimeError(f'{len(missing)} missing matrix or vector records. See missing.csv.')
    join(records,trapdir)
    stats=summarize(records,out)
    if os.getenv('REQUIRE_TRAPS')=='yes':
        assert stats['all_traps']==32832

if __name__=='__main__':
    main(*map(Path,sys.argv[1:4]))
