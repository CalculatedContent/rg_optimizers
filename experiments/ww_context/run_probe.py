"""Activation and local sensitivity probes, independent of the archived weight fits."""
import csv, gc, hashlib, json, sys, tempfile, traceback
from pathlib import Path
import numpy as np
import torch
from adapter import load_model
from resolve import download
from contextprobe import _hash, validate_context
from diagnose import diagnose
sys.path.insert(0, str(Path('../ww_standard').resolve()))
from campaign import split_text

BASE=Path('results')
OUT=Path('signals')
WINDOWS=[0,21,42,63]
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run_one(row, text):
    name=row['repo'].split('/')[-1]+'-'+str(row['step'])
    saved=json.loads((BASE/'records'/name/'record.json').read_text())
    assert saved['sha']==row['sha'] and saved['weight_sha256']==row['weight_sha256']
    validate_context(saved['paired'], saved['test'])
    assert row['weight']=='model.safetensors' and saved['preflight']=='passed'
    selected={k:row['files'][k] for k in ('model.safetensors','config.json','tokenizer.json')}
    with tempfile.TemporaryDirectory() as td:
        p=download(dict(row, files=selected), td)
        assert digest(p/'config.json')==saved['config_sha256']
        assert digest(p/'tokenizer.json')==saved['tokenizer_sha256']
        model,tok,_=load_model(p,row['family'])
    ids=np.asarray(tok.encode(text,add_special_tokens=False),dtype='<i8')
    raw=np.stack([ids[i:i+257] for i in saved['test']['window_starts']])
    assert _hash(raw)==saved['test']['target_sha'] and _hash(raw[:,1:])==saved['test']['labels_sha']
    assert _hash(raw[:,:256])==saved['paired']['full_input_sha']
    x=raw[WINDOWS,:256].copy()
    records=diagnose(model,torch.from_numpy(x),torch.from_numpy(raw[WINDOWS,1:].copy()),
                     [saved['test']['nll'][i] for i in WINDOWS])
    assert [r['block'] for r in records]==list(range(saved['n_layers']))
    for r in records:
        r.update(model=saved['model'],step=row['step'],sha=row['sha'],weight_sha256=row['weight_sha256'],
                 windows=','.join(map(str,WINDOWS)),input_sha=_hash(x),test_target_sha=saved['test']['target_sha'])
    json.dumps(records,allow_nan=False)
    with (OUT/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print('PROBED',name,len(records),_hash(x),flush=True)

if __name__=='__main__':
    torch.set_num_threads(3)
    torch.manual_seed(1225)
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        text=split_text(json.loads((BASE/'test.json').read_text()),td)
    plan=json.loads((BASE/'plan.json').read_text())
    assert len(plan)==22
    failed=[]
    for i,row in enumerate(plan):
        try:
            run_one(row,text)
        except Exception:
            traceback.print_exc(limit=6)
            failed.append([row['repo'],row['step']])
            if len(failed)==2 and i==1: break
        gc.collect()
    (OUT/'failures.json').write_text(json.dumps(failed))
    if failed: raise RuntimeError(failed)
