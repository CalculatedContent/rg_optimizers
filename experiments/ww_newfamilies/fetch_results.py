"""Retrieve the run artifacts listed in runs.csv and verify their GitHub SHA-256 digests.

Only measurement records and pip freezes are extracted. No files are executed.
"""
import csv, hashlib, io, json, os, re, time, zipfile
from pathlib import Path

REPO='CalculatedContent/rg_optimizers'
BASE=f'https://api.github.com/repos/{REPO}/actions'
def fetch(suffix):
    import requests
    for attempt in range(4):
        try:
            r=requests.get(BASE+suffix,headers={'Authorization':'Bearer '+os.environ['GH_TOKEN'],
                           'Accept':'application/vnd.github+json'},timeout=120)
            if r.status_code!=200:raise ValueError(f'HTTP {r.status_code}')
            return r
        except (requests.RequestException,ValueError) as exc:
            if attempt==3:raise RuntimeError(f'could not read GitHub endpoint {suffix}') from None
            time.sleep(4*(1+attempt))

def extract(content,dest):
    n=0
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        for item in z.infolist():
            if item.is_dir():continue
            name=Path(item.filename)
            if not (not name.is_absolute() and '..' not in name.parts and len(name.parts)<=3
                    and all(re.fullmatch(r'[A-Za-z0-9_.-]+',v) for v in name.parts)):
                raise ValueError('bad artifact path')
            if name.name!='environment.txt' and not name.name.endswith(('.json.gz','.error.txt')):continue
            if item.file_size>8_000_000:raise ValueError('oversize worker file')
            data=z.read(item)
            target=dest/name
            target.parent.mkdir(exist_ok=True,parents=True)
            if target.exists() and target.read_bytes()!=data:raise ValueError('artifact collision')
            target.write_bytes(data)
            n+=name.name.endswith('.json.gz')
    return n

def download(run,raw):
    tag=run['batch'];run_id=int(run['run_id'])
    assert re.fullmatch('[a-z0-9_]+',tag)
    meta=fetch(f'/runs/{run_id}').json()
    assert meta['head_sha']==run['commit'] and meta['head_repository']['full_name'].lower()==REPO.lower()
    assert meta['status']=='completed', (tag,meta['status'])
    items=[]
    for p in range(1,7):
        part=fetch(f'/runs/{run_id}/artifacts?per_page=100&page={p}').json()
        items+=part['artifacts']
        if len(items)>=part['total_count']:break
    big=[i for i in items if i['name']=='measured-'+tag]
    count=0
    for i in big or items:
        key=i['name']
        assert re.fullmatch('[a-zA-Z0-9_-]+',key)
        content=fetch('/artifacts/'+str(int(i['id']))+'/zip').content
        assert 'sha256:'+hashlib.sha256(content).hexdigest()==i['digest']
        count+=extract(content,raw/tag if big else raw/tag/key)
    print(tag,meta['conclusion'],count,'checkpoint records',flush=True)
    return dict(**run,conclusion=meta['conclusion'],returned=count,artifacts=[{k:i[k] for k in ['id','name','digest','size_in_bytes']} for i in big or items])

def pack(raw,out):
    out.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(out/'measurements.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(raw.rglob('*')):
            if f.is_file() and (f.name=='environment.txt' or f.name.endswith(('.json.gz','.error.txt'))):
                z.writestr(zipfile.ZipInfo(f.relative_to(raw).as_posix()),f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)

if __name__=='__main__':
    raw=Path('downloaded');out=Path('bundle')
    raw.mkdir(exist_ok=True);out.mkdir(exist_ok=True)
    metadata=[]
    for run in csv.DictReader(open('runs.csv')):
        try:metadata.append(download(run,raw))
        except Exception as e:
            print('Uncollected',run['batch'],str(e)[:140])
            metadata.append(dict(**run,conclusion='retrieval failed',returned=0))
    (out/'provenance.json').write_text(json.dumps(metadata,indent=2)+'\n')
    if not any(q['returned'] for q in metadata):raise RuntimeError('No checkpoint records downloaded')
    # Preserve the original 4.57.3 evaluations separately. Their HF5 rotary
    # config fell back to 10000 instead of the published base of 500000.
    if (raw/'medium').exists():
        for path in (raw/'medium').glob('convergent-*'):
            dest=raw/'superseded'/'medium'/path.name
            dest.parent.mkdir(exist_ok=True,parents=True); path.rename(dest)
    pack(raw,out)
