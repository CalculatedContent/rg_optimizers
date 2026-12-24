"""Index the release metadata surveyed in this sweep, without any model data."""
from pathlib import Path
import csv,re,collections,json
from show import L
selected=collections.defaultdict(set)
for r in csv.DictReader(open('plan.csv')):selected[r['repo']].add(r['model'])
data={r['repo']:r for r in L('')}
rows=[]
for n in sorted(selected.keys() | data.keys()):
    d=data.get(n,{})
    refs=[t for t in d.get('refs',{}) if t!='main']
    weights=[i for i in d.get('files',[]) if i.endswith(('.safetensors','.pth','.bin','.pt'))]
    c=d.get('cfg') or d.get('nested') or d.get('config') or {}
    if n in selected:reason='selected'
    elif d.get('gated'):reason='gated'
    elif not d.get('main'):reason='metadata not resolved'
    elif n in {'timaeus/dodecahedron-67m-v2','lumasik/SLIM-1-base-chkp2500'}:reason='alias of selected release'
    elif n in {'lumasik/SLIM-1-base','EleutherAI/pythia-14m','bigscience/bloom-560m','m-a-p/neo_7b'}:reason='tokenizer source'
    elif re.search('Chuxin|loss-to-loss|batch-concentration|288domains-vertex|marin-seed-noise|Jinrui/hscale|context_pretrain_2',n,re.I):reason='different configurations or branches of training'
    elif re.search('Aquila|CRFM|GoLLeM|olmo2-1b-traj|trillionlabs|EleutherAI/pythia-|SmolLM2-|gemstones|ettin|OpenELM',n,re.I):reason='existing study or separate sweep'
    elif len(refs)<5 and len(weights)<5:reason='few weight files and refs in this listing'
    else:reason='unscheduled candidate'
    rows.append(dict(repository=n,metadata_sha=d.get('main'),architecture=c.get('model_type'),nonmain_refs=len(refs) if d else '',weight_like_paths=len(weights) if d else '',status=reason,models=' '.join(sorted(selected[n])),source='https://huggingface.co/'+n))
with open('screen.csv','w') as f:
    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
print(len(rows),collections.Counter(r['status'] for r in rows))
