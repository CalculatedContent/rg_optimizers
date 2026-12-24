from select_runs import *
rows.clear()
for path in sorted(list(Path('seeds').glob('*.json'))+list(Path('catalog').glob('EleutherAI__pythia-160m*.json'))+[Path('catalog/EleutherAI__pythia-410m-deduped.json')]):
 d=json.loads(path.read_text());repo=d['repo']
 if 'pythia-' in repo and re.search('m-(deduped|(?:data-|weight-)?seed[1-9])$',repo):
    family='Pythia deduped' if 'deduped' in repo else 'Pythia '+('data' if '-data-' in repo else 'weight')+' control' if '-data-' in repo or '-weight-' in repo else 'PolyPythias'
    put(d,family,'step',refs(d,r'step(\d+)'),[1000,5000,10000,25000,50000,80000,110000,143000])
 if '0.5B-Intermediate' in repo:put(d,'Tri','branch_number',refs(d,r'(\d+)'),8,'Tri-0.5B')
# Round-robin heavy checkpoints through all workers before filling remaining slots.
rows.sort(key=lambda r:0 if r['family']=='Tri' else 1 if '410m' in r['model'] else 2)
write('larger',rows)
