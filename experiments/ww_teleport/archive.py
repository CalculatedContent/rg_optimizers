"""Pack and restore spectra, source metadata, API tables and verification evidence."""
from pathlib import Path
from hashlib import sha256
import json, sys, zipfile
base=Path(__file__).resolve().parent
out=base/'archive'
idx=out/'manifest.json'
if sys.argv[1:]==['--pack']:
    out.mkdir(exist_ok=True)
    bundles={p.name:sorted(x for x in p.rglob('*') if x.is_file()) for p in (base/'raw').glob('step*')}
    bundles['verification']=[base/'raw'/n for n in ('ww_preview.zip','verification_report.json','packages.txt')]
    bundles['verification']+=sorted((base/'check').glob('rebuilt*.json'))
    bundles['verification']+=[base/'initial.csv']
    assert len(bundles)==11
    manifest={}
    for n,paths in bundles.items():
        p=out/(n+'.zip')
        with zipfile.ZipFile(p,'w') as z:
            for path in paths:
                k=zipfile.ZipInfo(path.relative_to(base).as_posix(),(2026,12,20,0,0,0))
                z.writestr(k,path.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=8)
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
            dest=(base/member).resolve()
            if not dest.is_relative_to(base) or dest in seen:raise ValueError(member)
            seen.add(dest)
            data=z.read(member)
            if dest.exists():
                if dest.read_bytes()!=data:raise ValueError('Conflicting file '+member)
            else:
                dest.parent.mkdir(exist_ok=True,parents=True)
                dest.write_bytes(data)
print('Verified',len(seen),'files')
