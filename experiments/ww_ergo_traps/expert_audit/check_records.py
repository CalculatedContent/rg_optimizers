"""Verify native WeightWatcher rows, match packed slices to original IDs, and export a single table."""
from pathlib import Path
import csv, json, math, collections, zipfile, hashlib

here=Path(__file__).parent.resolve()
root=here/'raw'
archive=here/'expert_audit.zip'
if not (root/'init/inventory/inventory.json').is_file() and archive.is_file():
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            assert (root/name).resolve().is_relative_to(root)
            if (root/name).is_file():
                assert z.read(name)==(root/name).read_bytes()
            else:
                z.extract(name,root)

inv=json.loads((root/'init/inventory/inventory.json').read_text())
assert len(inv)==65
assert all(x['revision']=='173c7520f36aca27fd694aeb5835c42b1a182827' for x in inv)
records=[]
for path in sorted(root.glob('*/*/*/native.csv')):
    r,=list(csv.DictReader(path.open()))
    m=json.loads((path.parent/'meta.json').read_text())
    h=inv[m['block']+1]
    assert m['header_sha256']==h['header_sha256'] and h['shard']==m['shard']
    assert m['ww']=='0.9.3' and m['ww_sha']=='8a82ea0e8c9e46c3f347499b74e16080ef19e474'
    t=h['tensors'][m['key']]
    start,stop=[v+h['header_bytes'] for v in t['data_offsets']]
    role=m['role']
    dims=t['shape']
    source=m['analyzed'].removesuffix('.weight')
    assert r['name']==m.get('local_name',source)
    if role in ('down','up'):
        assert len(dims)==3 and m['expert'] in (95,96,97) and m['block']==1
        assert source==m['key']+f".expert_{m['expert']:03d}"
        assert r['name']==m['key']+'.expert_000'
        assert m['kwargs']['include_moe_experts'] and m['kwargs']['randomize']
        unit=(stop-start)//dims[0]
        assert unit==67108864 and t['dtype']=='BF16'
        start+=m['expert']*unit
        stop=start+unit
        dims=dims[1:]
        assert math.isclose(float(r['norm']),m['trace'],rel_tol=1e-6)
    elif role=='V':
        assert m['key'].endswith('.attention.wqkv.weight') and dims==[10240,8192]
        dims=[1024,8192]
        start=stop-1024*8192*2
    else:
        assert role=='gate' and dims==[8192,256]
    assert [m['lo'],m['hi']]==[start,stop]
    assert sorted(dims)==[int(r['M']),int(r['N'])]
    assert m['kwargs']['layers']==[int(r['layer_id'])]
    traps=int(r['num_traps'])
    assert traps==int(r['rand_num_spikes']) and traps>=0
    b,scale,hi=[float(r[k]) for k in ['rand_bulk_max','rand_W_scale','max_rand_eval']]
    small,big=sorted(dims)
    cutoff=b+(small/big)**.25*(b/small)**(1/3)/scale**(4/3)
    assert (hi>cutoff)==(traps>0)
    assert 0<=float(r['rand_distance'])<=math.sqrt(math.log(2))
    records.append(dict(shard=m['shard'],block=m['block'],projection=source,role=role,
                        source_expert=m.get('expert',''),seed=m['seed'],rep=m['rep'],num_traps=traps,
                        M=small,N=big,alpha_WWFit=r['alpha'],rand_distance=r['rand_distance'],
                        rand_num_spikes=r['rand_num_spikes'],max_rand_eval=hi,rand_bulk_max=b,
                        trap_threshold=cutoff,max_over_threshold=hi/cutoff,lambda_max=r['lambda_max'],
                        trace=r['norm'],source_byte_start=start,source_byte_stop=stop,sha256=m['sha256'],
                        native_name=r['name'],native_id=r['layer_id'],input_tensor=m['key'],
                        workflow_run=50718064225 if 'expert' in m else 50717753318))
k=collections.Counter(t['role'] for t in records)
print('Verified',k)
print('Positive counts by projection',[(v['projection'],v['rep'],v['num_traps']) for v in records if v['num_traps']])
exp=[t for t in records if t['role']=='down' and t['source_expert']==96]
for t in records:
    if t['role'] in ('up','down'):
        print(t['projection'],t['seed'],t['num_traps'],t['alpha_WWFit'],t['rand_distance'],t['max_over_threshold'],t['sha256'][:12])
assert len({v['block'] for v in records if v['role']=='gate'})==63
assert len({v['block'] for v in records if v['role']=='V'})==64
assert len(records)==135 and len(exp)==5 and len({x['sha256'] for x in exp})==1
assert len({x['seed'] for x in exp})==5 and len({x['max_rand_eval'] for x in exp})==5
assert {x['source_expert'] for x in records if x['role']=='down'}=={95,96,97}
assert len({x['sha256'] for x in records})==131
records.sort(key=lambda t:(dict(down=0,up=1,gate=2,V=3)[t['role']],t['block'],t['source_expert'],t['rep']))
with (here/'recheck.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]))
    w.writeheader()
    w.writerows(records)
if not archive.exists():
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for base in (root/'init',root/'ex2'):
            for p in sorted(base.rglob('*')):
                if p.is_file():
                    z.write(p,p.relative_to(root).as_posix())
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for name in z.namelist():assert (root/name).read_bytes()==z.read(name)
print('Archive verified',hashlib.sha256(archive.read_bytes()).hexdigest())
