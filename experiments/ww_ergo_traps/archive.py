"""Make or safely expand a verified archive of public API results. No weights."""
from pathlib import Path
from hashlib import sha256
import json, sys, zipfile
base=Path(__file__).resolve().parent
raw=base/'raw'
out=base/'archive'
idx=out/'manifest.json'
if sys.argv[1:]==['--pack']:
    out.mkdir(exist_ok=True)
    assert len(list(raw.glob('block_*/[KQ]_*.csv')))==392
    manifest={}
    for start in range(0,64,16):
        paths=[raw/'packages.txt'] if start==0 else []
        for i in range(start,start+16):
            paths.extend(sorted((raw/f'block_{i:02d}').glob('*')))
        p=out/f'blocks-{start:02d}-{start+15:02d}.zip'
        with zipfile.ZipFile(p,'w') as z:
            for path in paths:
                key=zipfile.ZipInfo(path.relative_to(raw).as_posix(),(2026,12,20,0,0,0))
                z.writestr(key,path.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=7)
        manifest[p.name]=dict(sha256=sha256(p.read_bytes()).hexdigest(),files=len(paths))
    idx.write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
elif sys.argv[1:]!=['--extract']:raise SystemExit('Use --pack or --extract')
seen=set()
for name,entry in json.loads(idx.read_text()).items():
    p=out/name
    if p.parent.resolve()!=out.resolve() or sha256(p.read_bytes()).hexdigest()!=entry['sha256']:raise ValueError(name)
    with zipfile.ZipFile(p) as z:
        if len(z.namelist())!=entry['files']:raise ValueError(name)
        for member in z.namelist():
            dest=(raw/member).resolve()
            if not dest.is_relative_to(raw.resolve()) or dest in seen:raise ValueError(member)
            seen.add(dest)
            data=z.read(member)
            if dest.exists():
                if dest.read_bytes()!=data:raise ValueError('Conflicting file '+member)
            else:
                dest.parent.mkdir(exist_ok=True,parents=True)
                dest.write_bytes(data)
print('Verified',len(seen),'files')
