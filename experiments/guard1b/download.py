"""Fetch only pinned, unquantized safetensors. Verify contents prior to loading."""
import hashlib,json,subprocess,urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# The licensed public distributions have byte-identical HF payloads.
sources={
 'guard':('meta-llama/Llama-Guard-3-1B','acf7aafa60f0410f8f42b1fa35e077d705892029',
          'alpindale/Llama-Guard-3-1B','758d9d0f17f85db2fb7fae0dd9ec67bb9b099592',
          'e010146ce3209c8e1485021cbea5462f3f04461be924a066b6c0d80085b17957'),
 'base':('meta-llama/Llama-3.2-1B','4e20de362430cd3b72f300e6b0f18e50e7166e08',
          'NousResearch/Llama-3.2-1B','a9745ffc3556f145a830ac0c203509ba860582a3',
          '68a2e4be76fa709455a60272fba8e512c02d81c46e6c671cc9449e374fd6809a')}
def get(key):
    official,pin,repo,revision,expected=sources[key]
    info=dict(official=official,distribution=repo,file='model.safetensors',expected=expected)
    for rev in ('/revision/'+pin,''):
        try:
            url=f'https://huggingface.co/api/models/{official}{rev}?blobs=true'
            with urllib.request.urlopen(url,timeout=25) as f:
                meta=json.load(f)
            obj=next(v for v in meta['siblings'] if v['rfilename']=='model.safetensors')
            info.update(official_revision=meta['sha'],official_sha256=obj['lfs']['sha256'],official_bytes=obj['size'])
            break
        except Exception as e:
            print('metadata unavailable',official,rev,type(e).__name__)
    print('Provenance',info,flush=True)
    if 'official_sha256' in info:
        assert info['official_sha256']==expected, info
    path=Path(key+'.safetensors')
    for ref in (revision,'main'):
        url=f'https://huggingface.co/{repo}/resolve/{ref}/model.safetensors'
        if subprocess.call(['curl','-fsSL','--retry','2','--max-time','540','--proto','=https','-o',str(path),url])==0:
            break
    else: raise RuntimeError('Download failed for '+repo)
    with path.open('rb') as f:
        h=hashlib.file_digest(f,'sha256').hexdigest()
    info.update(revision=ref,sha256=h,size=path.stat().st_size)
    assert h==expected and info.get('official_bytes',info['size'])==info['size'],info
    print('Verified',info,flush=True)
    return key,info

if __name__=='__main__':
    Path('results').mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        data=dict(pool.map(get,sources))
    Path('results/provenance.json').write_text(json.dumps(data,indent=2))
