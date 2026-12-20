"""Check the reconstructed tensors, compare against the 0.7.7 release and verify native WW fits."""
from pathlib import Path
from statistics import mean,stdev
from math import isclose,sqrt
import csv,json,io,zipfile,hashlib
import numpy as np

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'raw'
OUT=ROOT/'results'
def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
fits=read(OUT/'fits.csv')
pairs=read(OUT/'changes.csv')
summary=read(OUT/'summary.csv')
names={(int(r['step']),r['variant'],r['tensor']):r for r in fits}
assert len(fits)==len(names)==740 and len(pairs)==370 and len(summary)==80
n_verified=0
for step in (50,500,1000,1800):
    a=json.loads((ROOT/'check'/f'rebuilt{step}.json').read_text())['hashes']
    b=json.loads((RAW/f'step{step:04d}_after_teleport'/'meta.json').read_text())['weights']
    assert len(a)==185 and a=={k:v['sha256'] for k,v in b.items()}
    n_verified+=len(a)

for row in fits:
    key=f"step{int(row['step']):04d}_{row['variant']}"
    p=RAW/key
    m=json.loads((p/'meta.json').read_text())['weights'][row['tensor']]
    assert row['tensor_sha256']==m['sha256'] and row['role']==m['role'] and int(row['block'])==m['block']
    p=p/m['chunk']
    label=row['tensor'].removesuffix('.weight')
    with np.load(p/'spectra.npz',allow_pickle=False) as z:x=z[row['role']]
    ok=True
    for pkg,meth in [('ww','ww'),('sharp_mp','slope')]:
        src,=[r for r in read(p/f'{pkg}.csv') if r['name']==label]
        assert (src['status']=='success')==(row[meth+'_status']=='ok')
        if src['status']!='success':
            assert row[meth+'_alpha']==''
            ok=False
            continue
        assert float(src['alpha']).hex()==float(row[meth+'_alpha']).hex()
        assert int(src['num_pl_spikes'])==int(row[meth+'_k'])
        if pkg=='sharp_mp':
            u=max(float(src['xmin']),float(src['sharp_mp_bulk_mean'])*(1+sqrt(float(src['sharp_mp_q'])))**2)
            assert int(row['slope_h'])==sum(x>=u)
            ok=ok and int(row['slope_h'])>=10 and int(row['slope_k'])>=1
    assert ok==(row['paired']=='True')
for p in pairs:
    v,w=[names[int(p['step']),p[k],p['tensor']] for k in ('left','right')]
    assert (v['tensor_sha256']==w['tensor_sha256'])==(p['weights_identical']=='True')
    for k in ('ww_alpha','slope_alpha'):
        if v[k] and w[k]:assert float(w[k])-float(v[k])==float(p['delta_'+k])
        else:assert not p['delta_'+k]
for r in summary:
    g=[v for v in fits if all(r[k]==v[k] for k in ('step','role','variant')) and v['paired']=='True']
    assert len(g)==int(r['paired'])
    for m in ('ww','slope'):
        values=[float(x[m+'_alpha']) for x in g]
        if values:assert isclose(mean(values),float(r[m+'_mean']),rel_tol=1e-12)
        if len(values)>1:assert isclose(stdev(values),float(r[m+'_sd']),abs_tol=1e-10)
preview=RAW/'ww_preview.zip'
assert hashlib.sha256(preview.read_bytes()).hexdigest()==json.loads((ROOT/'assets.json').read_text())['ww_preview.zip']['sha256']
errors=[]
with zipfile.ZipFile(preview) as z:
    for file in z.namelist():
        if not file.endswith('.csv'):continue
        step,variant=Path(file).stem.removeprefix('ww_step').split('_',1)
        data=list(csv.DictReader(io.StringIO(z.read(file).decode('utf-8'))))
        assert len(data)==72
        for r in data:
            t=r['longname'].replace('.attn.o','.attn.proj')+'.weight'
            v=names[int(step),variant,t]
            assert int(v['ww_k'])==int(r['num_pl_spikes'])
            errors.append(abs(float(v['ww_alpha'])-float(r['alpha'])))
assert len(errors)==720 and max(errors)<1e-9
controls=[p for p in pairs if p['comparison']=='teleport' and p['weights_identical']=='True']
assert len(controls)==200
for p in controls:
    assert p['left_selection']==p['right_selection']
    for k in ('ww','slope'):
        assert p['delta_'+k+'_alpha'] in ('','0.0','-0.0')
print(f'Validated {n_verified} reconstructed tensor hashes, 740 WWFit and Slope MP records, 370 changes, 200 unchanged controls, all 80 summaries.')
print(f'Fermion preview: {len(errors)} matching WWFit tail counts, max absolute alpha difference {max(errors):.6g}.')
