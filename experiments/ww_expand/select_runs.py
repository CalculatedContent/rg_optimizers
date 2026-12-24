"""Select matched snapshots using published revision labels only."""
from pathlib import Path
import glob,json,re,collections,csv
rows=[]
def put(d,fam,axis,steps,count,model=None):
    name=model or d['repo'].split('/')[-1]
    ordered=sorted(steps)
    n=len(steps)
    if isinstance(count,list):
        keep=[min(ordered,key=lambda t:abs(t[0]-v)) for v in count]
    else:
        s=min(count,n)
        keep=[ordered[round(i*(n-1)/(s-1))] for i in range(s)]
    assert len(keep)==len(set(keep))
    for step,tag,rev,subdir in keep:
        files=d.get('sample',d)['files']
        if subdir:files=[f[len(subdir):] for f in d['files'] if f.startswith(subdir)]
        weight=next(f for f in ['model.safetensors','pytorch_model.bin'] if f in files)
        tok=next(f for f in ['tokenizer.json','vocab.json','tokenizer.model','qwen.tiktoken'] if f in files)
        rows.append(dict(family=fam,model=name,repo=d['repo'],main=d['main'],step=step,tag=tag,revision=rev,axis=axis,available=n,subdir=subdir,weights=weight,tokenizer=tok))
def refs(d,pattern):return [(int(m[1]),t,sha,'') for t,sha in d['refs'].items() if (m:=re.fullmatch(pattern,t)) and int(m[1])>0]
def paths(d,pattern):return [(int(m[1]),t.split('/model.safetensors')[0],d['main'],t[:-len('model.safetensors')]) for t in d['files'] if (m:=re.fullmatch(pattern,t)) and int(m[1])>0]
for path in sorted(list(Path('extra').glob('*.json'))+list(Path('catalog').glob('stanford*.json'))):
 d=json.loads(path.read_text());repo=d['repo'];org,model=repo.split('/')
 if org=='EleutherAI':
    put(d,'PolyPythias' if 'seed' in model else 'Pythia deduped','step',refs(d,r'step(\d+)'),[1000,5000,10000,25000,50000,80000,110000,143000])
 if org=='stanford-crfm':put(d,'Stanford CRFM','step',refs(d,r'checkpoint-(\d+)'),[1000,5000,20000,50000,100000,200000,300000,400000])
 if org=='BAAI':
    for phase in ('pretrain','annealing'):
        put(d,'Aquila',phase+'_iteration',paths(d,phase+r'/iter_(\d+)_hf/model.safetensors'),99,'Aquila-135M-'+phase)
 if org in ('qyxu1994','BabyLM-community','amosluna','Shamima'):
    put(d,{'amosluna':'BabyLM multilingual','Shamima':'BabyLM Llama'}.get(org,'BabyLM GPT2'),'chck_M',refs(d,r'chck_(\d+)M'),{'qyxu1994':19,'BabyLM-community':8,'amosluna':10,'Shamima':8}[org])
 if org=='Gemstone-Models' and model.split('-')[-1] in ['512x11','512x13','512x14','512x16','768x3','384x36']:put(d,'Gemstones','step',refs(d,r'step_(\d+)'),8)
 if org=='Mostafa8Mehrabi':put(d,'TinyStories Qwen3','step',paths(d,r'checkpoint-(\d+)/model.safetensors'),100)
 if org=='mcxfrank':
    for seed in [0,42,123]:
        put(d,'CHILDES','step',paths(d,'trajectory/seed'+str(seed)+r'/rung24M/step-(\d+)/model.safetensors'),8,'childes-24M-seed'+str(seed))
def write(name,data):
 with open(name+'.csv','w') as f:
    w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
 print(name,len(data),len(set(r['model'] for r in data)),collections.Counter(r['family'] for r in data))
assert len(set((r['model'],r['step']) for r in rows))==len(rows)
pilot=[]
for org in ['stanford-crfm','BAAI','qyxu1994','amosluna','BabyLM-community','mcxfrank','Mostafa8Mehrabi','Shamima','EleutherAI','Gemstone-Models']:
 pilot.append(next(r for r in rows if r['repo'].startswith(org+'/') and 'annealing' not in r['model']))
pilot.append(next(r for r in rows if r['family']=='PolyPythias'))
write('pilot',pilot)
write('replicas',[r for r in rows if r['repo'].startswith('EleutherAI/') and r not in pilot])
write('wide',[r for r in rows if not r['repo'].startswith('EleutherAI/') and r not in pilot])
