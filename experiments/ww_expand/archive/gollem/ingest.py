"""Verify the GoLLeM sweep, then export per-matrix fit tables and provenance.

Python 3.10+, NumPy, pandas. In this directory, run python ingest.py.
Supply the ZIPs listed in sources.json as raw/<first-index>.zip, or pass
--fetch to download with gh using the reader's own repository access.
"""
import argparse,hashlib,io,json,zipfile,time,subprocess,gzip
from pathlib import Path
import numpy as np,pandas as pd
args=argparse.ArgumentParser()
args.add_argument('--wait',action='store_true')
args.add_argument('--fetch',action='store_true')
cfg=args.parse_args()
ref='8fcfe6d1b358b790921ea4e2d8050686bf1963d6'
source=json.load(open('source.json'))
arts=json.load(open('sources.json'))
assert len(source)==414 and len(arts)==107
rows=[]; inventory=[]
Path('raw').mkdir(exist_ok=True)
for art in arts:
    lo,hi=map(int,art['name'].split('-')[1::2])
    file=Path(f'raw/{lo}.zip')
    if cfg.fetch and not file.exists():
        with file.open('wb') as fd:subprocess.run(['gh','api',f"repos/CalculatedContent/rg_optimizers/actions/artifacts/{art['id']}/zip"],check=True,stdout=fd)
    if cfg.wait:
        for trial in range(300):
            if file.exists() and file.stat().st_size==art['size_in_bytes']:break
            time.sleep(1)
    assert file.stat().st_size==art['size_in_bytes']
    assert 'sha256:'+hashlib.sha256(file.read_bytes()).hexdigest()==art['digest'],file
    with zipfile.ZipFile(file) as z:
        members={s for s in z.namelist() if not s.endswith('/')}
        assert len(members)==len([s for s in z.namelist() if not s.endswith('/')])
        for ind in range(lo,hi):
            repo,rev,path,size,sha=source[ind]
            name=Path(path.replace('/','__')).stem
            run=path.split('/')[0]
            inv=json.loads(z.read(name+'/inventory.json'))
            members.remove(name+'/inventory.json')
            shapes={k:v for k,v in inv['shapes'].items() if len(v)==2}
            stored=len(shapes)
            digest=hashlib.sha256()
            kv=0
            for matrix,sz in list(shapes.items()):
                if matrix.endswith('qkv.weight'):
                    assert sz[0]==sz[1]*3,(matrix,sz)
                    kv+=1
                    for view in 'KQV':shapes[matrix.replace('qkv',view)]=[sz[1],sz[1]]
            assert len(shapes)==inv['count'] and kv>0
            for matrix,sz in sorted(shapes.items()):
                root=name+'/'+matrix+'/'
                for suffix in ['metrics.json','mle.csv','slope_mp.csv','modes.csv.gz','diagnostics.json','spectra.npz']:
                    members.remove(root+suffix)
                a=json.loads(z.read(root+'metrics.json'))
                assert sorted(a)==['mle','slope_mp']
                diag=json.loads(z.read(root+'diagnostics.json'))
                assert diag['source_sha']==ref and diag['weightwatcher']=='0.9.4'
                view=matrix.split('.')[-2]
                if view not in ['K','Q','V']:view='stored'
                block=int(matrix.split('.')[1]) if matrix.startswith('blocks.') else -1
                with np.load(io.BytesIO(z.read(root+'spectra.npz')),allow_pickle=False) as data:
                    obs=data['observed']
                assert np.isfinite(obs).all() and len(obs)==min(sz)
                if view=='stored':
                    digest.update(matrix.encode());digest.update(obs.astype('<f8').tobytes())
                w=obs[obs>0];w=w/w.sum()
                er=np.exp(-(w*np.log(w)).sum())
                assert 1<=er<=min(sz)+1e-6
                for e,v in a.items():
                    assert v['source_matrix']==matrix
                    assert v['analysis_complete']
                    if v['fit_ok']:
                        assert np.isfinite(v['alpha']) and v['alpha']>1 and v['num_pl_spikes']>0
                    assert [v['M'],v['N']]==sorted(sz)
                    rows.append(dict(index=ind,run=run,step=inv['step'],view=view,block=block,estimator=e,effective_rank=er,**v))
            inventory.append(dict(index=ind,repo=repo,revision=rev,path=path,sha256=sha,bytes=size,run=run,step=inv['step'],depth=kv,width=inv['shapes']['tok.weight'][1],stored_matrices=stored,stored_plus_split=len(shapes),stored_spectra_sha256=digest.hexdigest(),weightwatcher=ref,artifact=art['id']))
        assert not members,(lo,hi,list(members)[:4])
    if len(inventory)%10<=(hi-lo)-1:print('Verified checkpoints',len(inventory),flush=True)
m=pd.DataFrame(inventory)
x=pd.DataFrame(rows)
assert len(m)==167 and m.index.is_unique and m.sha256.nunique()==167
assert set(m['index'])==set(range(247,414))
assert not x.duplicated(['index','estimator','source_matrix']).any()
m['same_spectra']=m.duplicated('stored_spectra_sha256',keep=False)
m.to_csv('gollem_checkpoints.csv',index=False)
x.to_csv('gollem_metrics.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':4})
view=x[x.view.isin(['K','Q'])].copy()
assert len(view)==4*m.depth.sum()
view=view.merge(m[['index','path','sha256']],on='index',validate='many_to_one')
view=view.rename(columns={'view':'role','effective_rank':'er','fit_ok':'valid','num_pl_spikes':'k','sha256':'uid'})
view['family']='GoLLeM';view['model']=view.run
view['seed']='default';view['ppl']=np.nan;view['valid']=view.valid.astype(int)
view.loc[view.valid.eq(0),'alpha']=np.nan
view['family model seed step uid ppl role block estimator alpha k M N D er valid index path'.split()].to_csv('gollem_kq.csv.gz',index=False,compression={'method':'gzip','mtime':0})
print('Models/revisions/fits',m.run.nunique(),len(m),len(x))
print('Duplicate-spectrum files',m.same_spectra.sum())
print(m[m.same_spectra][['run','step','path']].to_string(index=False))
print('index conflicts',m[m.duplicated(['run','step'],keep=False)][['run','step','path']])
print(x.groupby(['view','estimator']).fit_ok.agg(['sum','size']))
print(m.groupby('run').step.agg(['size','nunique','min','max']))

