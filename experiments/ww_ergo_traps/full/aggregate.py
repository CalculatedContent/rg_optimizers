"""Independently reconcile the full test with the immutable checkpoint inventory.

Run as python aggregate.py <directory-of-downloaded-results> <destination>.
A nonempty missing.csv or an inconsistent count fails the build.
"""
from check import plan, validate, ROOT, BASE, WW_SHA, REV, INV
import csv, json, re, math, sys, gzip, hashlib, os
from pathlib import Path
from collections import Counter
def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def write(path,rows,fields):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fields,extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
def splitrows():
    qk=read(BASE/'results'/'diagnostics.csv')
    v=read((BASE/'expert_audit'/'recheck.csv') if (BASE/'expert_audit').exists() else ROOT.parent/'native'/'recheck.csv')
    prev={}
    for r in qk+[r for r in v if r['role']=='V']:
        role=r['role']
        block=int(r['block'])
        assert role in 'KQV' and int(r['num_traps'])==int(float(r['rand_num_spikes']))>=0
        name=f'layers.{block}.attention.{role.lower()}_proj'
        assert name not in prev
        s=block+2
        key=f'layers.{block}.attention.wqkv.weight'
        x=INV[s-1]
        off=x['header_bytes']+x['tensors'][key]['data_offsets'][0]
        nr=8192 if role=='Q' else 1024
        start=off+{'Q':0,'K':8192,'V':9216}[role]*8192*2
        prev[name]=dict(shard=s,block=block,name=name,key=key,role=role,expert=None,seed=int(r['seed']),
            M=nr,N=8192,sha256=r.get('sha256',r.get('slice_sha256')),lo=start,hi=start+nr*8192*2,
            api='prior WeightWatcher.analyze',kind='split',num_traps=int(r['num_traps']),rand_num_spikes=int(r['num_traps']),
            max_rand_eval=r['max_rand_eval'],rand_bulk_max=r['rand_bulk_max'],trap_threshold=r['trap_threshold'],
            rand_distance=r['rand_distance'],alpha=r.get('slope_alpha',r.get('alpha_WWFit')),estimator='WWFit' if role=='V' else 'Slope MP',
            status='measured',source_run=50717753318 if role=='V' else 50712805863)
    assert len(prev)==192
    return list(prev.values())
def checked(m,w):
    assert w['ww_sha']==WW_SHA and w['revision']==REV
    assert w['name']==m['name'] and w['shard']==m['shard']
    assert re.fullmatch('[a-f0-9]{64}',w['sha256'])
    edge=validate(w,m)
    assert math.isclose(edge,w['trap_threshold'],rel_tol=1e-11)
    if m['shard']==1:
        assert (m['lo'],m['hi'])==(w['byte_start'],w['byte_stop'])
        assert len(w['shuffled_eigenvalues_desc'])==8192
        assert sum(v>edge for v in w['shuffled_eigenvalues_desc'])==w['num_traps']
        assert all(v['analyze_count']==v['streamed_count'] for v in w['smoke'])
        w.update(api='streamed Gram + WeightWatcher.mp_fit')
    else:
        assert all(m[k]==w[k] for k in ['lo','hi','role','key','expert','seed','block'])
        n=w['ww_raw']
        assert n['num_traps']==n['rand_num_spikes']==w['num_traps']
        assert n['name']==(m['name'] if m['expert'] is None else m['key']+'.expert_000')
        for k in ('max_rand_eval','rand_bulk_max','rand_W_scale','rand_distance'):
            assert n[k]==w[k]
        w['alpha']=n.get('alpha') if n.get('status')=='success' else None
        w['estimator']='WWFit'
    return {**m,**w,'status':'measured','kind':'scale' if m['role']=='norm' else 'weight'}
fields='shard block name role expert kind status num_traps seed M N rand_num_spikes max_rand_eval rand_bulk_max rand_W_scale trap_threshold rand_distance alpha estimator sha256 key lo hi api seconds source_run'.split()
def main(src,out):
    out.mkdir(parents=True,exist_ok=True)
    wanted={m['name']:m for m in plan()}
    actual={}
    def add(w,f):
        name=w['name']
        m=wanted[name]
        rec=checked(m,w)
        rec['source_run']=os.getenv('INITIAL_RUN','50723077724') if m['shard']<=2 else os.getenv('GITHUB_RUN_ID','')
        if name in actual:
            for k in ('sha256','num_traps','seed'):
                assert rec[k]==actual[name][k],(name,k,f)
        actual[name]=rec
    for f in sorted(src.rglob('b*-c*-w*.jsonl')):
        for line in f.read_text().splitlines():
            if line.strip():add(json.loads(line),f)
    for name in ['output','tok_embeddings']:
        for f in sorted(src.rglob(name+'.json')):add(json.loads(f.read_text()),f)
    missing=[{**v,'kind':'scale' if v['role']=='norm' else 'weight','status':'missing'} for k,v in wanted.items() if k not in actual]
    allrows=sorted(list(actual.values())+missing+splitrows(),key=lambda x:(x['shard'],x['name']))
    assert len(allrows)==32832 and len({r['name'] for r in allrows})==len(allrows)
    write(out/'matrices.csv',allrows,fields)
    write(out/'missing.csv',missing,fields)
    found=[r for r in allrows if r.get('num_traps',0)>0]
    found.sort(key=lambda r:-r['num_traps'])
    write(out/'positive.csv',found,fields)
    one=[dict(shard=s,tensor=k,length=t['shape'][0],reason='one-dimensional') for s,h in enumerate(INV,1) for k,t in h['tensors'].items() if len(t['shape'])==1]
    write(out/'vectors.csv',one,['shard','tensor','length','reason'])
    assert len(one)==639
    with gzip.open(out/'evidence.jsonl.gz','wt') as fout:
        for a in actual.values():fout.write(json.dumps(a,separators=(',',':'))+'\n')
    print('Validated',len(actual),'of',len(wanted),'stored matrices.',len(missing),'missing.')
    print('Extra K/Q/V slices',192,'Unique positive matrices and views',len(found))
    lines=['# ERGO correlation traps across all 65 shards','',
       f'**{len(actual):,} of 32,640 stored matrices checked. {len(missing):,} missing.** The 192 separate K/Q/V projections come from the preceding verified API runs.','',
       '![Trap counts by shard, expert and layer](Ergo_All_Traps.png)','',
       '[Plot (PDF)](Ergo_All_Traps.pdf) · [Layer table](matrices.csv) · [Positive rows](positive.csv) · [Missing rows](missing.csv) · [One-dimensional vectors](vectors.csv) · [Native records](evidence.jsonl.gz)','',
       '| Group | Measured | Positive | Max traps |','|---|---:|---:|---:|']
    for key in ('weight','scale','split'):
        zz=[v['num_traps'] for v in allrows if v['kind']==key and v['status']=='measured']
        lines.append(f'| {key} | {len(zz):,} | {sum(z>0 for z in zz):,} | {max(zz) if zz else "—"} |')
    lines+=['','Each row reports one permutation. The packed experts are identified by the source tensor and original expert index. Repeated permutations can yield different counts. A missing value is left blank. The 63 expert normalization tables are separate from learned weight projections. A trap count for a fused QKV matrix need not match its individual slices.','','For the vocabulary matrices the full-entry permutation precedes streamed Gram accumulation. The native WeightWatcher MP fit receives the complete shuffled spectrum. We check agreement with the public API on two smaller controls. All other stored matrices use the public WeightWatcher analyze method.','',
        f'Checkpoint Amazon-FMR/Ergo-bf16 at `{REV}`. WeightWatcher 0.9.3 at `{WW_SHA}`.']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    if os.getenv('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f:
            f.write('\n'.join(lines[:3]+lines[8:12])+'\n')
    return len(missing)
if __name__=='__main__':
    n=main(Path(sys.argv[1]),Path(sys.argv[2]))
    if n and '--allow-partial' not in sys.argv:sys.exit(1)
