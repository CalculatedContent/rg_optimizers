"""Replay precision.py log-curvature, add CDF and robustness diagnostics."""
import csv,sys,json,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
from scipy.ndimage import gaussian_filter1d
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CROSS=ROOT/'crossover'
OUT=HERE/'out'
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT))
from crossover.additional.recover import load as added
from crossover.controls.replay import load as controls
BANDWIDTHS=(.12,.24,.48)
METRICS=['pdf','cdf','ccdf','integrated_ccdf','integrated_cdf']
def data():
    values={}
    metadata=[]
    for source,path,records in [
         ('atlas',ROOT/'atlas.csv',json.loads((ROOT/'atlas.json').read_text())),
         ('extra',ROOT/'extra.csv',json.loads((ROOT/'extra.json').read_text())),
         ('additional',CROSS/'additional/manifest.csv',added()),
         ('control',CROSS/'controls/controls.csv',controls())]:
        with path.open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==len(records)
        for r in rows:
            label=r['label'];m=int(r['m']);n=int(r['n'])
            x=np.asarray(records[label],dtype='<f8')
            assert len(x)==m and x[0]>=0 and x[-1]>0 and np.isfinite(x).all() and (np.diff(x)>=0).all()
            assert label not in values and hashlib.sha256(x.tobytes()).hexdigest()==r['digest'],label
            values[label]=x
            metadata.append(dict(label=label,cohort=source,family='Muon' if r['group'].startswith('Muon-') else r['group'],
                  role=r.get('role',''),m=m,n=n,near_zero=int((x<=1.e-12*x[-1]).sum()),
                  digest=r['digest'],shape='square' if n==m else 'rectangular'))
    assert len(values)==2462 and len({r['digest'] for r in metadata})==2462
    return values,pd.DataFrame(metadata)
def curves(x,bw,points=256):
    # Match the archived distribution, grid, mask, smoothing and derivative conventions.
    z=np.log(x[x>0])
    if len(z)<20 or np.ptp(z)<1.e-10:return None
    grid=np.linspace(z[0],z[-1],points)
    dx=grid[1]-grid[0]
    counts,_=np.histogram(z,bins=np.r_[grid-dx/2,grid[-1]+dx/2])
    assert counts.sum()==len(z)
    dens=gaussian_filter1d(counts.astype(float),bw/dx,mode='constant')
    dens/=dens.sum()*dx
    surv=(np.cumsum(dens[::-1])[::-1]-.5*dens)*dx
    cdf=(np.cumsum(dens)-.5*dens)*dx
    assert np.max(abs(surv+cdf-1))<1.e-10
    zz,idx,cnt=np.unique(z,return_index=True,return_counts=True)
    if len(zz)<8:return None
    def smooth(u):
        return gaussian_filter1d(np.interp(grid,zz,np.log(u)),bw/dx,mode='nearest')
    levels=dict(pdf=np.log(np.maximum(dens,1.e-300))-grid,
        cdf=smooth((idx+.5*cnt)/len(z)),ccdf=smooth((len(z)-idx-.5*cnt)/len(z)),
        integrated_ccdf=np.log(np.maximum(surv,1.e-300)),integrated_cdf=np.log(np.maximum(cdf,1.e-300)))
    mask=(grid>np.quantile(z,.1))&(grid<np.quantile(z,.9))&(grid>grid[0]+2*bw)&(grid<grid[-1]-2*bw)&(dens>dens.max()*1.e-6)
    assert np.all(np.diff(levels['cdf'])>=-1e-10) and np.all(np.diff(levels['ccdf'])<=1e-10)
    return grid,levels,mask
def scan(x,bw,points=256):
    c=curves(x,bw,points)
    if c is None:return {}
    grid,levels,mask=c
    eligible=np.flatnonzero(mask)
    if not len(eligible):return {}
    out={}
    dx=grid[1]-grid[0]
    for metric,v in levels.items():
        slope=np.gradient(v,dx)
        curv=np.gradient(slope,dx)
        j=eligible[np.argmax(np.abs(curv[eligible]))]
        t=np.exp(grid[j])
        rank=int((x>=t).sum())
        assert rank==len(x)-np.searchsorted(x,t)
        # Additional diagnostic. An extremum of absolute curvature need not be
        # an inflection. Check the signs at one smoothing width on either side.
        w=max(1,round(bw/dx))
        turn=int(curv[j-w]*curv[j+w]<0) if j>=w and j+w<len(grid) and mask[j-w] and mask[j+w] else None
        out[metric]=dict(rank=rank,cutoff=t,slope=slope[j],curvature=curv[j],
                         boundary=int(j in [eligible[0],eligible[-1]]),turn=turn)
    return out
def analyze(job):
    label,x=job
    primary=[scan(x,b) for b in BANDWIDTHS]
    fine=scan(x,.24,512)
    resolved=x[x>x[-1]*1.e-12]
    numeric=scan(resolved,.24) if len(resolved)!=len(x) else primary[1]
    return label,primary,fine,numeric
def save(name,x):
    opts={'compression':{'method':'gzip','mtime':0}} if name.endswith('.gz') else {}
    x.to_csv(OUT/name,index=False,float_format='%.10g',**opts)
def main(workers=2):
    values,meta=data()
    t=time.time();rows=[]
    with ProcessPoolExecutor(workers) as pool:
        for idx,(label,primary,fine,numeric) in enumerate(pool.map(analyze,values.items(),chunksize=8),1):
            n=len(values[label])
            for method in METRICS:
                r=dict(label=label,metric=method,n=n,available=sum(method in q for q in primary))
                for suffix,c in zip(('12','24','48'),primary):
                    r.update({key+suffix:v for key,v in c.get(method,{}).items()})
                if r['available']==3:
                    ranks=[w[method]['rank'] for w in primary]
                    r.update(span=(max(ranks)-min(ranks))/n,stable=int((max(ranks)-min(ranks))<=.1*n))
                if method in fine and method in primary[1]:
                    r['fine_rank']=fine[method]['rank'];r['grid_delta']=abs(r['fine_rank']-r['rank24'])/n
                if method in numeric and method in primary[1]:
                    r['resolved_rank']=numeric[method]['rank'];r['trim_delta']=abs(r['resolved_rank']-r['rank24'])/n
                rows.append(r)
            if idx%500==0:print(idx,round(time.time()-t,1),flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==2462*len(METRICS) and not df.duplicated(['label','metric']).any()
    for name,g in df.groupby('metric'):save(name+'.csv.gz',g)
    save('manifest.csv.gz',meta)
    from summarize import summarize
    summarize(df,meta)
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 2)
