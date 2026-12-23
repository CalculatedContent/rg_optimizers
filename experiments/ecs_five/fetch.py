import sys,json,hashlib,subprocess,pathlib
def get(url,path,h):
    path=pathlib.Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(['curl','-fsSL','--retry','5','--retry-all-errors','--max-time','600',url,'-o',str(path)],check=True)
    with path.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest() if len(h)==64 else hashlib.sha1(f'blob {path.stat().st_size}\0'.encode()+f.read()).hexdigest()
    assert digest==h,(path,digest,h)
    print(path,digest)
name=sys.argv[1]
repo,sha,files=json.load(open('pins.json'))[name]
for file,h in files.items():
    get(f'https://huggingface.co/{repo}/resolve/{sha}/{file}','models/'+name+'/'+file,h)
get('https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet','test.parquet','5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91')
