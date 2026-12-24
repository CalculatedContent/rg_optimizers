from pathlib import Path
import json,sys,re
def read(name):
 for p in Path('local').glob('*.json'):
    d=json.load(open(p))
    if (d['repo']==name):return d
def L(name):
 return [json.load(open(p)) for p in Path('local').glob('*.json') if re.search(name,p.name,re.I)]
if __name__=='__main__':
 for d in sorted(L(sys.argv[1] if len(sys.argv)>1 else ''),key=lambda d:d['repo']):
    c=d.get('cfg') or d.get('nested') or d['config']; r=list(d['refs']);f=d.get('sample_files') or d['files']
    print(d['repo'],len(r),len(d['files']),c.get('model_type'),c.get("n_embd",c.get('hidden_size')),c.get('max_position_embeddings',c.get('n_positions')),r[1:3], ' '.join(f)[:165] if len(sys.argv)>1 else '')
