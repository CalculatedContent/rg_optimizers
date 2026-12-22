"""Download only pinned public inputs, or verify files already present."""
from pathlib import Path
import hashlib, tarfile, json, os
import requests
version='9b3b8f601de0ce40333bd1981657b4a85717ad3c'
def digest(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def download(url,path,sha=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        tmp=path.with_name(path.name+'.part')
        with requests.get(url,stream=True,timeout=(30,150)) as r,tmp.open('wb') as f:
            r.raise_for_status()
            for chunk in r.iter_content(2**20):
                f.write(chunk)
        if sha and digest(tmp)!=sha:raise ValueError(f'Hash mismatch for {path.name}')
        tmp.replace(path)
    if sha and digest(path)!=sha:raise ValueError(f'Hash mismatch for {path.name}')
    print('verified' if sha else 'downloaded',path.name,flush=True)

def ww():
    target=Path(os.environ.get('WW_SRC','.'))/'weightwatcher'
    hashes=json.loads(Path('weightwatcher_hashes.json').read_text())
    if not target.is_dir():
        tmp=Path(os.environ['SCRATCH'])/'source.tar.gz'
        download('https://codeload.github.com/CalculatedContent/WeightWatcher/tar.gz/'+version,tmp)
        payload={}
        with tarfile.open(tmp) as archive:
            for member in archive:
                path=Path(member.name)
                if member.isfile() and len(path.parts)==3 and path.parts[1]=='weightwatcher' and path.name in hashes:
                    data=archive.extractfile(member).read()
                    if hashlib.sha256(data).hexdigest()!=hashes[path.name]:
                        raise ValueError(path.name)
                    payload[path.name]=data
        assert set(payload)==set(hashes)
        target.mkdir(parents=True)
        for name,data in payload.items():
            (target/name).write_bytes(data)
    for name,sha in hashes.items():
        assert digest(target/name)==sha,name
    print('verified WeightWatcher source',version,flush=True)

if __name__=='__main__':
    ww()
    rows=json.loads(Path('Q35.json').read_text())
    for item in rows+[json.loads(Path('dataset.json').read_text())]:
        ds=item['repo']=='Salesforce/wikitext'
        url='https://huggingface.co/'+('datasets/' if ds else '')+item['repo']+'/resolve/'+item['sha']+'/'+item['filename']
        path=Path(os.environ['DATA']) if ds else Path(os.environ['QDIR'])/item['filename']
        download(url,path,item['sha256'])
