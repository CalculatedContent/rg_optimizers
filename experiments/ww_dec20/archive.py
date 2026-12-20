"""Pack or verify and restore raw WeightWatcher output, without model weights."""
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from hashlib import sha256
import sys,json

HERE=Path(__file__).resolve().parent
RAW=HERE/'raw'
ARCH=HERE/'archive'
INDEX=ARCH/'manifest.json'

def pack():
    plan=json.loads((HERE/'plan.json').read_text())
    ARCH.mkdir(exist_ok=True)
    chunks={}
    for key,info in plan.items():
        ids=sorted(map(int,info['blocks']))
        for j in range(0,len(ids),7):
            blocks=ids[j:j+7]
            paths=[]
            for idx in blocks:
                block=RAW/key/f'{idx:02d}'
                assert (block/'spectra.npz').is_file(),block
                paths.extend(sorted(block.glob('*')))
            fn=f'{key}-{blocks[0]:02d}-{blocks[-1]:02d}.zip'
            with ZipFile(ARCH/fn,'w') as z:
                for p in paths:
                    zi=ZipInfo(p.relative_to(RAW).as_posix(),(2026,12,20,0,0,0))
                    z.writestr(zi,p.read_bytes(),compress_type=ZIP_DEFLATED,compresslevel=7)
            chunks[fn]={'sha256':sha256((ARCH/fn).read_bytes()).hexdigest(),'blocks':blocks,'files':len(paths)}
    data=(RAW/'packages.txt').read_bytes()
    (ARCH/'packages.txt').write_bytes(data)
    INDEX.write_text(json.dumps(dict(packages_sha256=sha256(data).hexdigest(),chunks=chunks),indent=2)+'\n')
    print(len(chunks),'parts, max bytes',max((ARCH/fn).stat().st_size for fn in chunks))

def unpack():
    manifest=json.loads(INDEX.read_text())
    def put(p,data):
        if p.exists():
            if p.read_bytes()!=data: raise ValueError(f'Refusing to overwrite {p}')
        else:
            p.parent.mkdir(exist_ok=True,parents=True)
            p.write_bytes(data)
    data=(ARCH/'packages.txt').read_bytes()
    if sha256(data).hexdigest()!=manifest['packages_sha256']:raise ValueError('Package manifest mismatch')
    put(RAW/'packages.txt',data)
    seen=set()
    for file,d in manifest['chunks'].items():
        p=ARCH/file
        if p.parent.resolve()!=ARCH.resolve() or sha256(p.read_bytes()).hexdigest()!=d['sha256']:
            raise ValueError(file)
        with ZipFile(p) as z:
            assert len(z.namelist())==d['files']
            for name in z.namelist():
                dest=(RAW/name).resolve()
                if not dest.is_relative_to(RAW.resolve()) or dest in seen:raise ValueError(name)
                seen.add(dest)
                put(dest,z.read(name))
    print('Checked',len(seen),'raw files')

if __name__=='__main__':
    if sys.argv[1:]==['--pack']:pack()
    elif sys.argv[1:]!=['--extract']:raise SystemExit('Specify --pack or --extract')
    unpack()
