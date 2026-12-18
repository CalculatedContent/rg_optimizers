"""Reanalyze Modern-29M stored spectra on pinned CPU estimators.
python rerun.py DATA_DIR OUTPUT_DIR [--workers 2] [--partial]"""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import argparse, hashlib,sys,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from weightwatcher import WW_sharp_mp,WW_silverstein,WW_fit_backends,WW_powerlaw,constants
import analysis as a
PIN='13301de90abbefe97aafc47989fe060d699aea3b'
SHAS={'WW_sharp_mp':'5f0246da1fb33c9d004fffa6a1e6f47e63443665','WW_silverstein':'106fac28e9a5cf6445df6493b644f66d0cd6c2e3','WW_fit_backends':'1046f64102f824cd123f1498a16d88f9ada64bfd','WW_powerlaw':'d44fc97f174d13d2248d5197e5bdcc318b60c0ce','constants':'c00276e1dcce0cddd13590fba546389bd8d6ad41'}
def verify():
    for mod in [WW_sharp_mp,WW_silverstein,WW_fit_backends,WW_powerlaw,constants]:
        b=Path(mod.__file__).read_bytes()
        sha=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
        assert sha==SHAS[Path(mod.__file__).stem]
def schedule(d,partial):
    history=pd.read_csv(d/'history.csv').set_index('step')
    data=np.load(d/'spectra.npz')
    ix=pd.read_csv(d/'archive_index.csv').set_index('key')
    assert hashlib.sha256((d/'spectra.npz').read_bytes()).hexdigest()=='ff34bc9175c45af30f4800fcbea819cbcee78646dc56dec4cf42675af72e53c3'
    assert len(ix)==8442
    for name in data.files:
        if name=='EMBED':
            shape=(50304,384)
        else:
            rec=ix.loc['s43452_'+name]
            shape=(rec.rows,rec.cols)
        yield ('validation',43452,name,tuple(map(int,shape)),data[name])
    path=d/('partial.npz' if partial else 'archived_spectra.npz')
    if not partial:
        assert hashlib.sha256(path.read_bytes()).hexdigest()=='63ad6bd85e765b4ac0f8c0c4e0cac6390a82c3f2a7f3f7113556df213f061b17'
    with np.load(path) as z:
        for key,r in ix[ix.step.isin([42542,43452,45500])].iterrows():
            if partial and key not in z:continue
            x=z[key]
            assert a.esfingerprint(x)==r.sha256
            yield ('trajectory',int(r.step),r.matrix,(int(r.rows),int(r.cols)),x)
def compute(job):
    kind,step,name,shape,x=job
    ds,rows,sel=a.metrics((name,shape,x))
    for rec in rows:
        rec.update(matrix=name,step=step,source=kind,rows=shape[0],cols=shape[1],block=int(name[1]) if name.startswith('L') else -1,
                   role=name[3:] if name.startswith('L') else name,spectrum_sha256=a.esfingerprint(x))
    m={r['method']:r for r in rows}
    if m['Silverstein']['fit_status']=='ok':
        assert np.isclose(m['Silverstein']['fit_init_raw'],m['Slope_MP']['alpha'])
        assert m['Silverstein']['fit_init_source']=='sharp_mp'
    print(kind,step,name,m['Silverstein'].get('alpha'),m['Silverstein']['test_status'],flush=True)
    return rows,a.clean(sel)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('inputs',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--extract',action='store_true')
    opts=parser.parse_args();verify()
    out=opts.output;out.mkdir(parents=True,exist_ok=True)
    jobs=list(schedule(opts.inputs,opts.partial)); assert opts.partial or len(jobs)==169
    if opts.extract:
        np.savez_compressed(out/'spectra.npz', **{'%s_%d_%s'%j[:3]:j[4] for j in jobs})
        print('Exported',len(jobs),'verified spectra')
        return
    results=[];membership={}
    with ProcessPoolExecutor(opts.workers) as pool:
        for j,(rows,sel) in zip(jobs,pool.map(compute,jobs)):
            results.extend(rows);membership['%s_%d_%s'%j[:3]]=sel
            if len(membership)==43:
                a.table(out/'observed.csv',results)
                a.write(out/'membership.json',membership)
    a.table(out/'fits.csv',results)
    a.write(out/'membership.json',membership)
    a.write(out/'provenance.json',dict(ww=PIN,git_blobs=SHAS,partial=opts.partial,matrices=len(jobs),
             version=sys.version,numpy=np.__version__,scipy=__import__('scipy').__version__))
if __name__=='__main__':main()
