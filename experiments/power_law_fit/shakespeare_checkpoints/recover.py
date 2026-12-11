"""Recover immutable SGDM git snapshots before processing Actions artifacts."""
import os,json,zipfile,time,urllib.request,urllib.error
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
API='https://api.github.com/repos/CalculatedContent/rg_optimizers/'
class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args):
        redir=super().redirect_request(*args)
        if redir is not None:redir.remove_header('Authorization')
        return redir
def recover(job):
    url,what,dest=job
    if dest.exists():return
    for i in range(4):
        try:
            req=urllib.request.Request(API+url,headers={'Authorization':'Bearer '+os.environ['GH_TOKEN'],'Accept':what})
            with urllib.request.build_opener(SafeRedirect).open(req,timeout=100) as r: b=r.read()
            tmp=dest.with_suffix('.partial');tmp.write_bytes(b)
            with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
            tmp.replace(dest)
            print(dest.name,len(b),flush=True)
            return
        except Exception as ex:
            print(dest.name, type(ex).__name__,getattr(ex,'code',''),flush=True)
            time.sleep(3*(i+1))
    return str(dest)
if __name__=='__main__':
    import sys
    dest=Path('archives');dest.mkdir(exist_ok=True)
    jobs=[]
    if sys.argv[1]=='history':
        for row in json.loads((ROOT/'commits.json').read_text()):
            if row['step'] in (2000,100000):continue
            jobs.append(('contents/'+row['path']+'?ref='+row['sha'],'application/vnd.github.raw+json',dest/f"{row['seed']}_{row['step']}.zip"))
    else:
        for row in json.loads((ROOT/'artifacts.json').read_text()):
            jobs.append((f"actions/artifacts/{row['id']}/zip",'application/vnd.github+json',dest/f"{row['id']}.zip"))
    with ThreadPoolExecutor(max_workers=3) as pool: errors=list(filter(bool,pool.map(recover,jobs)))
    if errors:print('Unavailable inputs',errors,flush=True)
