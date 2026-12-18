"""From grid, PYTHONPATH=.:..:dyadic OPENBLAS_NUM_THREADS=1 python dyadic/logbands/study.py 2"""
from concurrent.futures import ProcessPoolExecutor
import csv, ctypes as ct, gzip, sys, time, subprocess
import numpy as np
from pathlib import Path
import panel, run
from search import ad, ks, TRUTHS
from bank import MODELS
from functools import lru_cache

HERE=Path(__file__).resolve().parent
NAMES=('AD','log_sqrt2','log_2','log_4')
def binning(x):
    # Use shared edges for all widths. The last finite boundary reaches the data maximum.
    median=np.median(x)
    extent=2*np.log2(x[-1]/median)
    edges=median*np.exp2(np.arange(4*(1+int(extent/4))+1)/2)
    out=[]
    length=int(np.searchsorted(edges,x[-1],side='left'))
    for stride in [1,2,4]:
        bins=max(1,(length+stride-1)//stride)
        b=edges[:1+stride*bins:stride]
        obs=np.diff(np.r_[np.searchsorted(x,b,side='right'),len(x)])
        assert len(b)==len(obs) and obs[-1]==0 and obs.sum()==len(x)//2
        out.append((b,obs))
    return out

def prepare(data,folder):
    global rows, grouped, kernel, directory
    kernel=ct.CDLL(str(HERE/'bands.so')).score
    kernel.argtypes=[ct.c_int]*5+[ct.c_void_p]*9
    kernel.restype=None
    directory=Path(folder)
    rows=[]; grouped=[]
    for n in sorted(set(map(len,data.values()))):
        labels=[name for name,x in data.items() if len(x)==n]
        x=np.stack([data[name] for name in labels])
        grids=[binning(v) for v in x]
        lengths=np.array([[len(e)-1 for e,_ in g] for g in grids],dtype=np.int32)
        bmax=4*lengths[:,2].max()+1
        edges=np.zeros((len(x),bmax))
        counts=np.zeros((len(x),3,bmax))
        for j,g in enumerate(grids):
            edges[j]=np.median(x[j])*np.exp2(np.arange(bmax)/2)
            for q,(e,y) in enumerate(g):
                assert np.array_equal(e,edges[j,:1+(len(e)-1)*2**q:2**q])
                counts[j,q,:len(y)]=np.sqrt(y+.375)
        grouped.append((x,np.median(x,axis=1),edges,lengths,counts))
        rows.extend(labels)

def score(i):
    z,F=np.load(directory/f'{i}.npy')
    med=np.interp(.5,F,z)
    loss=np.empty((len(rows),4))
    step=np.empty_like(loss,dtype=np.uint8)
    j=0
    for x,m,e,l,o in grouped:
        s=m[:,None]/med*np.exp(panel.OFF)
        k=j+len(x)
        arrays=[x,s,z,F,e,l,o,loss[j:k],step[j:k]]
        assert all(a.flags.c_contiguous for a in arrays)
        kernel(*x.shape,len(panel.OFF),len(z),e.shape[1],*[a.ctypes.data for a in arrays])
        j=k
    return loss,step

@lru_cache(maxsize=600)
def knots(folder,i):
    return np.load(Path(folder)/f'{i}.npy')

def evaluate(x,z,F,scale):
    p=np.interp(x/scale,z,F,left=0.,right=1.)
    return ad(p),ks(p)

def report(c,data,controls,loss,step):
    a,k,r=np.array(MODELS)[panel.IDS].T
    table=[];bins=[]
    for j,name in enumerate(rows):
        x=data[name]; n=len(x)
        for d,rule in enumerate(NAMES):
            l=loss[:,j,d]
            i=int(np.argmin(np.where(a>1,l,np.inf)))
            null=int(np.argmin(np.where(a<=0,l,np.inf)))
            alts=(a>1)&(l<=1.05*l[i])
            def rescore(b):
                z,F=knots(panel.directory(c),panel.IDS[b])
                scale=np.median(x)/np.interp(.5,F,z)*np.exp(panel.OFF[step[b,j,d]])
                full,dist=evaluate(x,z,F,scale)
                term=0.; h=0; empty=0
                if d:
                    edges,counts=binning(x)[d-1]
                    probs=np.maximum(0,np.diff(np.r_[np.interp(edges/scale,z,F,left=0,right=1),1.]))
                    h=len(edges)
                    empty=(counts[:-1]==0).sum()
                    components=4*(np.sqrt(counts+.375)-np.sqrt(n*probs+.375))**2/(n*h)
                    term=components.sum()
                    if b==i:
                        for lo,hi,num,prob,value in zip(edges,np.r_[edges[1:],np.inf],counts,probs,components):
                            bins.append(dict(label=name,method=rule,lo=lo,hi=hi,observed=num,expected=n*prob,term=value))
                if not np.isclose(l[b],full+term,atol=2e-10,rtol=1e-7):
                    raise ValueError((name,rule,l[b],full,term))
                return scale,z,F,full,dist,term,h,empty
            scale,z,F,full,dist,term,h,empty=rescore(i)
            rescore(null)
            record=dict(label=name,method=rule,alpha=a[i],onset=scale*r[i],k=n*k[i]/128,ratio=r[i],scale=scale,
               score=l[i],full_AD=full,full_KS=dist,band_loss=term,band_count=h,empty_finite=empty,
               alt='MP' if a[null]<0 else 'two_atom',alt_loss=l[null],win=int(l[i]<l[null]),
               near_lo=a[alts].min(),near_hi=a[alts].max(),edge=int(a[i] in (1.1,6.5) or k[i] in (1,127)
                            or r[i] in (1,20) or step[i,j,d] in (0,len(panel.OFF)-1)))
            if name in controls:
                suite,kind,rep=name.split(':')
                ta,tk,tr=TRUTHS[kind]
                test_ad,test_ks=evaluate(controls[name][1],z,F,scale)
                record.update(suite=suite,kind=kind,rep=rep,true_alpha=ta if ta>1 else None,true_onset=tr if ta>1 else None,true_k=tk,test_AD=test_ad,test_KS=test_ks)
            table.append(record)
    return table,bins

def write(filename,t):
    with gzip.GzipFile(str(HERE/filename),'wb',mtime=0) as raw:
        import io
        with io.TextIOWrapper(raw,encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=t[0].keys(),lineterminator='\n')
            w.writeheader()
            for entry in t:
                w.writerow({k:(f'{v:.11g}' if isinstance(v,float) else v) for k,v in entry.items()})

def study(workers):
    subprocess.run(['g++','-O3','-std=c++17','-march=native','-ffast-math','-ffp-contract=off','-fopenmp-simd','-fPIC','-shared',str(HERE/'bands.cpp'),'-o',str(HERE/'bands.so')],check=True)
    controls=run.simulation()
    allrows=[]; allbins=[]
    start=time.time()
    for c in panel.ratios():
        data=run.inputs(str(c))
        if c==1 or c==1/3:
            for part in (['square','large'] if c==1 else ['rect']):
                data.update(run.inputs(part))
        folder=panel.directory(c)
        Path(folder).mkdir(exist_ok=True,parents=True)
        todo=[(c,i) for i in panel.IDS if not (Path(folder)/f'{i}.npy').exists()]
        if todo:
            with ProcessPoolExecutor(workers) as pool:
                list(pool.map(panel.generate,todo,chunksize=3))
        prepare(data,folder)
        print('scoring',c,len(data),time.time()-start,flush=True)
        with ProcessPoolExecutor(workers,initializer=prepare,initargs=(data,folder)) as pool:
            result=list(pool.map(score,panel.IDS,chunksize=3))
        loss,step=map(np.stack,zip(*result))
        table,bins=report(c,data,controls,loss,step)
        allrows.extend(table)
        allbins.extend(bins)
        print('verified',c,len(table),time.time()-start,flush=True)
    assert len(allrows)==(1768+128)*4 and len({(r['label'],r['method']) for r in allrows})==len(allrows)
    write('fits.csv.gz',[r for r in allrows if r['label'] not in controls])
    write('controls.csv.gz',[r for r in allrows if r['label'] in controls])
    for method in NAMES[1:]:
        write('bins_'+method+'.csv.gz',[r for r in allbins if r['method']==method])
if __name__=='__main__':study(int(sys.argv[1]))
