"""Verify the GitHub Actions ZIP and partition the 4,800 refinement records by width."""
from pathlib import Path
import hashlib,io,csv,json,zipfile,gzip,argparse

HERE=Path(__file__).resolve().parent
SOURCE=dict(repository='CalculatedContent/rg_optimizers',run=50219674382,job=154883890769,
            artifact=17193731498,name='study-distorted',size=1382068,
            digest='c4fa8ca57ff4bcea3aebaf0c00a7a18a2a79a9b4d2eb87133fad32795fdc6685',
            head='3c308cc049aa6d58d6c5093de6389ee79fa2073a',
            weightwatcher='a1672e7d831eb473f03b016faa554cee8cbd3a55')
FILES=['grid_128.csv.gz','grid_160.csv.gz','grid_384.csv.gz','nulls.csv','paired.csv','recovery.csv','refined.csv.gz','stability.csv']

def extract(path):
    raw=path.read_bytes()
    assert len(raw)==SOURCE['size'] and hashlib.sha256(raw).hexdigest()==SOURCE['digest']
    files={}
    outputs={}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert sorted(z.namelist())==sorted(FILES)
        for name in sorted(FILES):
            b=z.read(name)
            files[name]=hashlib.sha256(b).hexdigest()
            if name!='refined.csv.gz':
                outputs[name]=b
                continue
            text=gzip.decompress(b).decode('utf8')
            header,*rows=text.splitlines(keepends=True)
            assert len(rows)==4800 and 'width' in header
            pos=header.strip().split(',').index('width')
            combined=[]
            for w in ['128','160','384']:
                selected=[s for s in rows if s.split(',')[pos]==w]
                assert len(selected)==1600
                combined.extend(selected)
                payload=(header+''.join(selected)).encode('utf8')
                compressed=io.BytesIO()
                with gzip.GzipFile(fileobj=compressed,mode='wb',mtime=0) as g:g.write(payload)
                outputs[f'actions_{w}.csv.gz']=compressed.getvalue()
            assert sorted(combined)==sorted(rows)
    assert max(map(len,outputs.values()))<425000
    for name,b in outputs.items():(HERE/name).write_bytes(b)
    info=dict(**SOURCE,members=files,outputs={n:hashlib.sha256(b).hexdigest() for n,b in outputs.items()})
    (HERE/'provenance.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n')

def verify():
    p=json.loads((HERE/'provenance.json').read_text())
    assert all(p[k]==v for k,v in SOURCE.items())
    for name,h in p['outputs'].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==h
    print('Verified',p['name'],len(p['outputs']),'files')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('zip',type=Path,nargs='?')
    args=p.parse_args()
    if args.zip:extract(args.zip)
    verify()
