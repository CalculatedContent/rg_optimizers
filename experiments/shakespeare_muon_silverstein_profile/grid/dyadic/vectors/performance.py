"""Regenerate matrix→checkpoint performance from the bundled checkpoint extract.

python performance.py
Optional raw re-extraction: python performance.py --paper <paper analysis dir>
 --raw <Shakespeare source data/raw> --fashion <Fashion retry01/results>
 --sgdm <sgdm_training_endpoint_measurements.csv> --control <control.zip>
 --arms <muon_arms.csv> --artifacts <real093 and SETOL ZIP folder>
 --long <../functional/cache> --epochs <classifiers.py --history output>.
Metrics are properties of the frozen checkpoint. Missing values stay blank.
"""
from pathlib import Path
import argparse,collections,csv,hashlib,json,math,re,zipfile

D=Path(__file__).resolve().parent
FIELDS='train_ppl val_ppl test_ppl train_accuracy val_accuracy test_accuracy sampled_train_ppl train_nll val_nll test_nll'.split()
def read(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))
def write(path, rows):
    with path.open('w',newline='') as f:
        keys=list(rows[0])
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n')
        w.writeheader();w.writerows(rows)
def checkpoint(r):
    g=r['group']; lab=r['label']
    if g in ('SETOL','Fashion','VGG'):return lab.rsplit('_',1)[0]
    if g.startswith('JEPA-'):return g
    return f"{g}_s{r['seed']}_t{r['step']}"

def extract(args,records):
    records_by_name={r['label']:r for r in records}
    rows={checkpoint(r):r for r in records}
    table={cp:dict(checkpoint=cp,**{f:'' for f in FIELDS},source='',checkpoint_sha256='',source_key='') for cp in rows}
    def add(cp,src,**vals):
        if cp not in table:return
        row=table[cp]
        for f,v in vals.items():
            if v is None or v=='':continue
            if row[f]!='':
                if f in FIELDS:
                    if not math.isclose(float(v),float(row[f]),rel_tol=1e-5,abs_tol=1e-7):
                        raise ValueError((cp,src,f,v,row[f]))
                else:assert row[f]==v
            else:row[f]=v
        if src not in row['source'].split('|'):
            row['source']='|'.join(filter(None,[row['source'],src]))
    for r in records:
        if r['ppl']:
            add(checkpoint(r),'atlas',val_ppl=r['ppl'])
    for r in read(args.paper/'Shakespeare-per-seed.csv'):
        if r['optimizer'] in ('SGDM','AdamW'):
            add(f"{r['optimizer']}_s{r['seed']}_t{r['step']}",'shakespeare',
                train_ppl=r['train'],val_ppl=r['validation'],test_ppl=r['test'],
                sampled_train_ppl=r['sampled_train'])
    for r in read(args.paper/'data/history.csv'):
        add('Modern29M_s42_t'+r['step'],'modern',
            train_ppl=r['train_full_ppl'],val_ppl=r['validation_ppl'],
            test_ppl=r['test_ppl'],sampled_train_ppl=r['train_minibatch_ppl'])
    for g,folder in [('AdamW','native'),('SGDM','sgdm')]:
        files=sorted((args.raw/folder/'runs').glob('seed_*/*/seed_*/result.json'))
        assert len(files)==5
        for f in files:
            data=json.loads(f.read_text());prefix=f"{g}_s{data['seed']}_t"
            for r in data['history']:
                add(prefix+str(r['step']),'short',val_accuracy=r['validation']['next_character_accuracy'],
                    val_ppl=r['validation']['perplexity'],sampled_train_ppl=math.exp(r['train_sample_loss']))
            for tag in ('endpoint','validation_selected'):
                r=data[tag]; cp=prefix+str(r['step'])
                for s,t in [('train','train'),('validation','val'),('test','test')]:
                    met=r['metrics'][s]
                    add(cp,'short',**{t+'_ppl':met['perplexity'],t+'_accuracy':met['next_character_accuracy']})
    for r in read(args.sgdm):
        add(f"SGDM_s{r['seed']}_t{r['step']}",'sgdm',
            train_accuracy=float(r['train_accuracy_percent'])/100,
            train_ppl=math.exp(float(r['train_full_ce_nats_per_character'])))
    for r in read(args.arms):
        if r['step']=='20000' and r['arm']=='momentum99':
            add('Muon-momentum99_s1340_t20000','arms',val_ppl=r['validation_ppl'])
    with zipfile.ZipFile(args.control) as z:
        for step in (13000,20000):
            r=json.loads(z.read(f'observations/step_{step:06d}.json'))
            assert r['step']==step
            add(f'Muon-control_s1340_t{step}','control',val_ppl=r['validation']['perplexity'],
                val_accuracy=r['validation']['next_character_accuracy'],sampled_train_ppl=math.exp(r['train_sample_loss']))
    for src in read(D.parent/'functional'/'sources.csv'):
        tag,aid=src['name'],src['artifact']
        if not tag.startswith(('sgdm-post-','shakespeare-sgdm-','shakespeare-native-','muon-long-')):continue
        p=args.long/(aid+'.zip')
        with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==src['sha256']
        with zipfile.ZipFile(p) as z:
            if tag.startswith('shakespeare-native-'):
                for r in csv.DictReader(z.read('per_seed.csv').decode().splitlines()):
                    if int(r['step'])<=20000:continue
                    cp=f"AdamW_s{r['seed']}_t{r['step']}"
                    add(cp,aid,val_accuracy=float(r['validation_accuracy_pct'])/100,
                        test_accuracy=float(r['test_accuracy_pct'])/100,
                        val_nll=r['validation_loss'],test_nll=r['test_loss'],
                        val_ppl=r['validation_ppl'],test_ppl=r['test_ppl'],
                        sampled_train_ppl=math.exp(float(r['sampled_train_loss'])))
                continue
            if tag.startswith('muon-long-'):
                prefix=f"Muon-{tag.split('-')[2]}_s1340_t"
                obs=[]
                for cp in table:
                    if not cp.startswith(prefix):continue
                    step=int(cp.removeprefix(prefix))
                    name=f'observations/step_{step:06d}.json'
                    if name in z.namelist():
                        r=json.loads(z.read(name))
                        assert r['step']==step
                        obs.append(r)
            else:
                prefix='SGDM_s'+re.search(r'seed-([0-9]+)',tag)[1]+'_t'
                obs=(json.loads(z.read('result.json'))['history'] if 'result.json' in z.namelist()
                     else json.loads(z.read('history.json')))
                obs=[r for r in obs if r['step']>20000]
            for r in obs:
                cp=prefix+str(r['step'])
                if cp not in table:continue
                add(cp,aid,sampled_train_ppl=math.exp(r['train_sample_loss']))
                for key,f in [('train','train'),('validation','val'),('test','test')]:
                    if not r.get(key):continue
                    v=r[key]
                    assert v['evaluated_targets']==(1003853 if f=='train' else 55769)
                    add(cp,aid,**{f+'_accuracy':v['next_character_accuracy'],
                                  f+'_nll':v['loss_nats_per_character'],f+'_ppl':v['perplexity']})
    matched=collections.defaultdict(set)
    for r in read(D/'matches.csv'):
        if not r['artifact'].startswith('real093-'):continue
        cp=checkpoint(records_by_name[r['label']])
        matched[r['artifact'],r['checkpoint']].add(cp)
    for aid,tag,size,check in json.loads((D/'sources.json').read_text()):
        if '-vgg-' in tag:continue
        p=args.artifacts/(tag+'.zip')
        assert p.stat().st_size==size and hashlib.sha256(p.read_bytes()).hexdigest()==check[7:]
        with zipfile.ZipFile(p) as z:
            for path in ['diagnostics/baselines.jsonl','sweep/baselines.jsonl']:
                if path not in z.namelist():continue
                for line in z.read(path).splitlines():
                    r=json.loads(line)
                    ids=matched[tag,r['checkpoint']]
                    if not ids and '-shakespeare-' in tag and r.get('step')==2000:
                        g='SGDM' if 'sgdm' in tag else 'AdamW'
                        ids={f"{g}_s{r['seed']}_t2000"}
                    if not ids:continue
                    assert len(ids)==1
                    cp=next(iter(ids))
                    if cp not in table:continue
                    if path.startswith('sweep') and table[cp]['checkpoint_sha256']:continue
                    vals={}
                    for s,t in [('train','train'),('validation','val'),('test','test')]:
                        for metric in ('accuracy','ppl','nll'):
                            if metric in r.get(s,{}):vals[t+'_'+metric]=r[s][metric]
                    add(cp,str(aid),**vals,checkpoint_sha256=r['checkpoint_sha256'],
                        source_key=path.split('/')[0]+':'+r['checkpoint'])
    history={(int(r['batch_size']),float(r['multiplier']),r['arm'],int(r['seed']),int(r['epoch'])):r
             for r in read(args.fashion/'trajectories.csv')}
    for cp in table:
        if not cp.startswith('fm_'):continue
        batch,lr,arm,seed,epoch=re.fullmatch(r'fm_b(\d+)_lr([^_]+)_(.+)_s(\d+)_e(\d+)',cp).groups()
        r=history[int(batch),float(lr.replace('p','.')),arm,int(seed),int(epoch)]
        add(cp,'fashion',val_accuracy=float(r['validation_accuracy_pct'])/100,val_nll=r['validation_loss'])
        if int(epoch) in (20,60):assert table[cp]['checkpoint_sha256']
    # Secondary performance checks at the two intermediate Fashion epochs.
    updates=json.loads(args.epochs.read_text())
    assert len(updates)==33
    mlp={x['label'].rsplit('_',1)[0]:x for x in read(D/'mlp.csv')}
    for cp,r in updates.items():
        assert cp in table and cp.endswith('_e'+str(r['epoch']))
        src=mlp[cp]
        for key,f in [('validation','val'),('train','train')]:
            if key not in r:continue
            v=r[key]
            assert math.isclose(v['accuracy'],1-v['errors']/v['n'])
            add(cp,src['artifact'],source_key=src['checkpoint'],
                **{f+'_accuracy':v['accuracy'],f+'_nll':v['loss']})
    # Record per-run maxima separately. These are not necessarily saved weights.
    summary=[]
    for aid in (16453828565,16454061949,16454201748,16453258137,16454066605):
        path=args.artifacts/f'{aid}.zip'
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        with zipfile.ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if not name.endswith('history.jsonl'):continue
                lr,seed=re.fullmatch(r'LR_(\d+)/seed_(\d+)/history.jsonl',name).groups()
                cp=f'setol_lr{lr}_seed{seed}'
                hist=list(map(json.loads,z.read(name).splitlines()))
                assert [r['epoch'] for r in hist]==list(range(1,len(hist)+1))
                t=max(hist,key=lambda x:x['test_correct'])
                v=max(hist,key=lambda x:x['val_correct'])
                f=hist[-1]
                matched_final=bool(table[cp]['checkpoint_sha256'])
                if matched_final:
                    raw=z.read(name.replace('history.jsonl','final.npz'))
                    assert hashlib.sha256(raw).hexdigest()==table[cp]['checkpoint_sha256']
                    add(cp,str(aid),val_accuracy=f['val_correct']/6000,test_accuracy=f['test_correct']/10000,
                        val_nll=f['val_ce'],test_nll=f['test_ce'])
                summary.append(dict(run=cp,artifact=aid,sha256=sha,path=name,
                    final_epoch=f['epoch'],final_verified=int(matched_final),
                    best_val_epoch=v['epoch'],best_val_accuracy=v['val_correct']/6000,
                    best_test_epoch=t['epoch'],best_test_accuracy=t['test_correct']/10000,
                    final_val_accuracy=f['val_correct']/6000,final_test_accuracy=f['test_correct']/10000))
    assert len(summary)==25 and sum(r['final_verified'] for r in summary)==5
    write(D/'setol_run_peaks.csv',summary)
    write(D/'performance_sources.csv',list(table.values()))

def build():
    records=read(D.parent/'atlas.csv')+read(D.parent/'extra.csv')
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('paper','raw','fashion','control','sgdm','arms','artifacts','long','epochs'):
        parser.add_argument('--'+arg,type=Path)
    args=parser.parse_args()
    if any(vars(args).values()):
        if not all(vars(args).values()):parser.error('All raw extraction arguments are required together')
        extract(args,records)
    src=read(D/'performance_sources.csv')
    table={r['checkpoint']:r for r in src}
    assert len(table)==len(src) and set(table)==set(map(checkpoint,records))
    out=[]
    for r in records:
        cp=checkpoint(r); a=table[cp]
        for f in FIELDS:
            if a[f]:
                val=float(a[f]);assert math.isfinite(val) and val>=0
                if 'accuracy' in f:assert val<=1
                if 'ppl' in f:assert val>=1
        if r['ppl']:assert math.isclose(float(r['ppl']),float(a['val_ppl']),rel_tol=1e-10)
        out.append(dict(label=r['label'],group=r['group'],seed=r['seed'],step=r['step'],checkpoint=cp,
                        **{k:a[k] for k in FIELDS},source=a['source']))
    assert len(out)==len(set(r['label'] for r in out))==1768
    write(D/'performance.csv',out)
    coverage=[]
    for g in sorted(set(r['group'] for r in out))+['ALL']:
        subset=[r for r in out if g=='ALL' or r['group']==g]
        ckpt={r['checkpoint'] for r in subset}
        for unit,panel in [('matrix',subset),('checkpoint',[table[k] for k in ckpt])]:
            coverage.append(dict(group=g,unit=unit,total=len(panel),
                any_metric=sum(any(r[f] for f in FIELDS) for r in panel),
                **{f:sum(bool(r[f]) for r in panel) for f in FIELDS}))
    write(D/'performance_coverage.csv',coverage)
    print(*coverage[-2:],sep='\n')
if __name__=='__main__':build()
