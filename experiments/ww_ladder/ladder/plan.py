"""Partition the immutable inventory into disjoint jobs. No dynamic user input."""
import collections
import itertools
import json
from pathlib import Path
from .sources import REPOS

HERE = Path(__file__).parent
RECORDS = json.loads((HERE/'checkpoints.json').read_text())
# family, label, depth, model width, original batch (tokens), checkpoints/job
SETTINGS = dict(zip(REPOS,[
    ('datadecide',10,8,144,32*2048,12),
    ('datadecide',20,16,192,64*2048,10),
    ('datadecide',60,16,384,96*2048,8),
    ('datadecide',90,16,528,160*2048,6),
    ('datadecide',150,12,768,192*2048,5),
    ('pythia',14,6,128,2097152,24),
    ('pythia',31,6,256,2097152,18),
    ('pythia',70,6,512,2097152,12),
    ('pythia',160,12,768,2097152,5),
    ('pythia',410,24,1024,2097152,2),
],strict=True))

def key(r):
    return r['repo'].split('/')[1]+'__'+r['revision']


def describe(r):
    family, size, depth, width, batch, _ = SETTINGS[r['repo']]
    return dict(uid=key(r),family=family,size_label_m=size,depth=depth,width=width,
                is_main=bool(r.get('aliases')),step=r['step'],seed=r['seed'],
                repo=r['repo'],revision=r['revision'],sha=r['sha'],
                expected_raw=4*depth+2,expected_derived=depth*(5 if family=='datadecide' else 3),
                nominal_tokens=r['step']*batch)


def plan():
    jobs = {}
    batches = []
    for repo, (fam, size, *_, chunk) in SETTINGS.items():
        records = [r for r in RECORDS if r['repo']==repo]
        label = f'{fam}-{size}m'
        jobs[label+'-final'] = [r for r in records if r.get('aliases')]
        assert len(jobs[label+'-final']) == 1
        rest = [r for r in records if not r.get('aliases')]
        batches.append([(f'{label}-{idx:03d}',list(rows))
                        for idx,rows in enumerate(itertools.batched(rest,chunk))])
    for group in itertools.zip_longest(*batches):
        jobs.update(b for b in group if b)
    flat=[r for val in jobs.values() for r in val]
    assert len(jobs)<=256 and len(flat)==len(set(map(key,flat)))==len(RECORDS)==1235
    assert set(map(key,flat))==set(map(key,RECORDS))
    return jobs


if __name__=='__main__':
    import os
    jobs=plan()
    selection=Path('replay.json')
    if selection.exists():
        wanted=json.loads(selection.read_text())
        assert wanted and len(wanted)==len(set(wanted)) and set(wanted)<=jobs.keys()
        jobs={k:jobs[k] for k in wanted}
    print('jobs',len(jobs),'checkpoints',sum(map(len,jobs.values())))
    if 'GITHUB_OUTPUT' in os.environ:
        with open(os.environ['GITHUB_OUTPUT'],'a') as stream:
            print('shards='+json.dumps(list(jobs)),file=stream)
    Path('plan.json').write_text(json.dumps(jobs,indent=1))
