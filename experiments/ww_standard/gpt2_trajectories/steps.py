"""Append explicitly pinned checkpoint records to the five runs. Never train or guess a step."""
import csv
import json
import math
import re
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from prepare import OUT, ROOT, api, dump, seal, sha, table

BASE = OUT/'protocol'


def read(p):
    return json.loads(p.read_text())


def validate():
    for line in (OUT/'SHA256SUMS').read_text().splitlines():
        h, fn=line.split('  ',1)
        assert sha(OUT/fn)==h,fn
    pins = {r['repo']:r for r in read(BASE/'inputs.json')['models']}
    index = list(csv.DictReader((OUT/'checkpoints.csv').open()))
    existing = {(r['repo'],r['checkpoint']):r['weight_sha256'] for r in index}
    assert len(existing)==len(index) and len(pins)==5
    hashes=set(existing.values())
    new=[]
    with (ROOT/'plan.csv').open() as f:
        rows=csv.DictReader(f)
        assert rows.fieldnames==['repo','step','revision','weight_sha256','source']
        for row in rows:
            repo=row['repo']
            assert repo in pins and re.fullmatch(r'0|[1-9][0-9]*',row['step'])
            assert re.fullmatch('[a-f0-9]{40}',row['revision'])
            assert re.fullmatch('[a-f0-9]{64}',row['weight_sha256'])
            assert row['source'].startswith('https://')
            label='step-'+row['step']
            if (repo,label) in existing:
                assert existing[repo,label]==row['weight_sha256']
                continue
            assert row['weight_sha256'] not in hashes, 'Duplicate or final weights'
            assert not (OUT/repo/label).exists()
            assert all((p['repo'],p['step'])!=(repo,row['step']) for p in new)
            hashes.add(row['weight_sha256'])
            new.append(row)
    return pins,index,sorted(new,key=lambda p:(p['repo'],int(p['step'])))


def discover(pins):
    """Inventory author-owned public datasets and sibling models, including other names."""
    for repo in pins:
        author=repo.split('/')[0]
        out=dict(models=[],datasets=[],errors=[])
        for kind,method in [('model',api.list_models),('dataset',api.list_datasets)]:
            try:
                ids=sorted(obj.id for obj in method(author=author))
            except Exception as e:
                out['errors'].append(str(e)[:250])
                continue
            for item in ids:
                obj=dict(id=item)
                out[kind+'s'].append(obj)
                if kind=='model' and item==repo:
                    continue
                try:
                    info=api.repo_info(repo_id=item,repo_type=kind,files_metadata=True)
                    obj['revision']=info.sha
                    obj['weight_candidates']=[dict(path=s.rfilename,bytes=s.size,sha256=s.lfs.sha256 if s.lfs else None)
                        for s in info.siblings if re.search(r'\.(safetensors|pt|bin|pth|ckpt|gguf|npz|msgpack|pkl)$',s.rfilename,re.I)
                        or (kind=='dataset' and (s.size or 0)>90000000 and not s.rfilename.endswith('.parquet'))]
                except Exception as e:
                    out['errors'].append([item,str(e)[:250]])
        dump(OUT/repo/'related.json',out)
        print('OTHER HUB REPOS',repo,len(out['models']),len(out['datasets']),len(out['errors']),flush=True)


def measure_step(row,pin):
    import gpt2_five as pilot
    repo=row['repo']
    rev=row['revision']
    info=api.model_info(repo,revision=rev,files_metadata=True)
    files={f.rfilename:f for f in info.siblings}
    assert info.sha==rev and 'config.json' in files and 'tokenizer.json' in files
    w=files['model.safetensors']
    assert w.lfs.sha256==row['weight_sha256'] and 190000000<w.size<600000000
    r=dict(pin,step=int(row['step']),unit='optimizer_step',sha=rev,lfs=w.lfs.sha256,
           size=w.size,step_evidence=row['source'],tokenizer_present=True)
    label='step-'+row['step']
    folder=OUT/repo/label
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        d=Path(temp)
        for f in ('windows.npy','windows.json'):
            shutil.copyfile(BASE/f,d/f)
        dump(d/'inputs.json',dict(models=[r]))
        pilot.OUT=d
        pilot.REPOS=[repo]
        pilot.run(0)
        pilot.report()
        run=d/r['model']
        result=read(run/'record.json')
        score=result['test']
        assert result['verified_weight_sha256']==r['lfs'] and result['sha']==rev
        assert score['labels_sha']==read(BASE/'windows.json')['labels_sha']
        assert math.isclose(math.exp(math.fsum(score['nll'])/16384),score['ppl'])
        shutil.copyfile(d/'summary.csv',run/'summary.csv')
        means={a['estimator']:a for a in csv.DictReader((run/'summary.csv').open()) if a['group']=='native'}
        matrices=list(csv.DictReader((run/'matrices.csv').open()))
        assert len(matrices)==172 and all(int(m['matrices'])==50 for m in means.values())
        seal(run)
        entry=dict(repo=repo,checkpoint=label,revision=rev,weight_sha256=r['lfs'],
                   source_run=sys.argv[2],loss=score['loss'],ppl=score['ppl'],
                   mle_fits=sum(a['status']=='success' and a['ww_estimator']=='MLE' for a in matrices),
                   slope_mp_fits=sum(a['status']=='success' and a['ww_estimator']=='Slope-MP' for a in matrices),
                   matrices=len(matrices)//2,path=folder.relative_to(OUT).as_posix())
        assert not folder.exists()
        run.rename(folder)
        return entry


if __name__=='__main__':
    pins,index,new=validate()
    print('VERIFIED ALREADY SAVED',len(index),'PENDING DISTINCT STEPS',len(new))
    if sys.argv[1]=='check':
        print('new='+str(len(new)))
    elif sys.argv[1]=='discover':
        discover(pins)
        shutil.copyfile(ROOT/'README.md',OUT/'README.md')
        seal(OUT)
    elif sys.argv[1]=='run':
        failures=[]
        for row in new:
            try:
                index.append(measure_step(row,pins[row['repo']]))
                table(OUT/'checkpoints.csv',list(index[0]),index)
                seal(OUT)
            except Exception as e:
                traceback.print_exc()
                failures.append(dict(row,error=str(e)[:500]))
        dump(OUT/'errors.json',failures)
        seal(OUT)
        if failures:
            raise SystemExit('Some checkpoint measurements failed. See errors.json.')
    else:
        raise ValueError('Unknown command')
