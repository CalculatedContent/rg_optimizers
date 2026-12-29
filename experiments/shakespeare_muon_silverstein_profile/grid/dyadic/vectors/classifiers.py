"""Add Fashion and verified SETOL per-mode diagnostics from matching snapshots."""
from augment import D, write_pack, from_weight, get_data
from weights import load_pt
from pathlib import Path
import argparse, json, zipfile, io, hashlib, csv, re
import numpy as np
SETOL={8:16453258137,16:16454066605}
def gen(folder,recovery,history):
    ref,meta=get_data()
    known={r['label'] for r in csv.DictReader((D/'matches.csv').open())}
    checks={int(r['artifact']):r['sha256'] for r in csv.DictReader((D/'setol_run_peaks.csv').open())}
    for lr,art in SETOL.items():
        with (folder/f'{art}.zip').open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==checks[art]
        with zipfile.ZipFile(folder/f'{art}.zip') as z:
            for seed in range(5):
                key=f'setol_lr{lr}_seed{seed}_fc'
                if key+'1' not in known:continue
                cp=f'LR_{lr}/seed_{seed}/final.npz'
                with np.load(io.BytesIO(z.read(cp)),allow_pickle=False) as f:
                    yield from_weight(meta[key+'3'],art,cp,f['4.weight'],ref)
    for k,r in meta.items():
        if not k.startswith('fashion_'):continue
        cp=r['source'].split('/recovery/inputs/')[-1]
        v=load_pt((recovery/cp).read_bytes())
        assert v['epoch']==int(r['step'])
        yield from_weight(r,'recovery',cp,v['model'][r['role'].lower()+'.weight'],ref)
    histories={}
    for art,tag,size,digest in json.loads((D/'fashion_sources.json').read_text()):
        seed=tag[-5:]
        p=folder/f'{art}.zip'
        with p.open('rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==digest[7:]
        with zipfile.ZipFile(p) as z:
            archive,=[n for n in z.namelist() if n.endswith('.zip')]
            raw=z.read(archive)
        with zipfile.ZipFile(io.BytesIO(raw)) as f:
            for k,r in meta.items():
                if not k.startswith('fm_') or not k.endswith('_FC3') or r['seed']!=seed:continue
                e=int(r['step'])
                setting,arm=re.fullmatch('fm_(b[0-9]+_lr[0-9p]+)_(.+)_s[0-9]+_e[0-9]+_FC3',k).groups()
                suffix={20:'source_epoch_020.pt',21:'epoch_021.pt',40:'epoch_040.pt',60:'final.pt'}[e]
                cp=f'runs/{setting.replace("p",".")}/{arm}/seed_{seed}/{suffix}'
                v=load_pt(f.read(cp))
                assert int(v['epoch'])==e
                stem=k.rsplit('_',1)[0]
                if history is not None and e in (21,40):
                    histories[stem]=v['history'][-1]
                for j in (1,2,3):
                    name=stem+f'_FC{j}'
                    if name in known:continue
                    yield from_weight(meta[name],art,cp,v['model'][f'fc{j}.weight'],ref)
        if history is not None:history.write_text(json.dumps(histories))
        print(tag,'done',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifacts',type=Path)
    parser.add_argument('recovery',type=Path)
    parser.add_argument('--history',type=Path)
    a=parser.parse_args()
    write_pack('mlp',gen(a.artifacts,a.recovery,a.history))
