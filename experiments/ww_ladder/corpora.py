from pathlib import Path
import json, sys
from ladder.sources import discover, write_manifest
root=Path('ladder')
if 'discover' in sys.argv:
    rows=[]
    missing=[]
    for corpus in ['fineweb','fineweb-edu','dclm-baseline','c4']:
        for size in (10,20,60,90,150):
            repo=f'allenai/DataDecide-{corpus}-{size}M'
            try:
                part=discover(repo)
                print(repo,len(part))
                rows.extend(part)
            except Exception as e:
                missing.append([repo,str(e)])
                print('::warning::',repo,str(e))
    Path('missing.json').write_text(json.dumps(missing,indent=2))
    assert rows
    write_manifest(rows,root/'checkpoints.json')
# Use FineWeb-Pro only as a common reference, never infer training exposure.
for name in ('probes','merge'):
    p=root/(name+'.py')
    p.write_text(p.read_text().replace('training_corpus','fineweb_pro_reference'))
p=root/'plan.py'
s=p.read_text()
p.write_text(s[:s.index('def plan():')]+"""
base={info[1]:info for info in SETTINGS.values() if info[0]=='datadecide'}
SETTINGS={repo:base[int(repo.rsplit('-',1)[1][:-1])] for repo in sorted({r['repo'] for r in RECORDS})}
def plan():
    jobs={}
    for repo,(_,size,*_) in SETTINGS.items():
        rows=[r for r in RECORDS if r['repo']==repo]
        chunk={10:22,20:16,60:12,90:10,150:8}[size]
        for i,batch in enumerate(itertools.batched(rows,chunk)):
            jobs[repo.split('/')[1]+f'-{i:03d}']=list(batch)
    assert 0<len(jobs)<=256 and len(set(map(key,RECORDS)))==len(RECORDS)==sum(map(len,jobs.values()))
    return jobs

"""+s[s.index("if __name__"):])
