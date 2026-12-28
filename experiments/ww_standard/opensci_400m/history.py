"""Check missing 400M weight uploads and public revision history without loading models."""
from refs import read, PREFIX, json, Path, ThreadPoolExecutor
from collections import defaultdict

gaps = [["dclm-300B-4096-lr0.006-2","iter_0060000","70c20f4768733450b16b7bd979771b3306694189"],["dclm-300B-4096-lr0.006-2","iter_0056000","2e8adb5efd018ee661b463ac1634cfb56533d91f"],["dclm-300B-4096-lr0.006-2","iter_0048000","a6b067b29692cfe9bf1310523e0853faa3634b5a"],["dclm-300B-4096-lr0.006-2","iter_0046000","642bc70510d9fc47ef0f5577173a4a78fdcd81d8"],["dclm-300B-4096-lr0.006-2","iter_0044000","001c102e504d7dc760721e1cdaa9eb50e3331916"],["dclm-300B-4096-lr0.006-2","iter_0040000","45874a3a064c59182572c34d87c6ce695337e78a"],["dclm-300B-4096-lr0.006-2","iter_0036000","3ead0fbd0073d8aea896c16ddb360451bf8e10d5"],["dclm-300B-4096-lr0.006-2","iter_0032000","e68d8197971d5b7c17ac4a352bedbad5504fdbbb"],["dclm-300B-4096-lr0.006-2","iter_0028000","6f99e6f64b492ec433add8d8fba7d778dcc22ee7"],["fineweb-edu-1.4t-300B-4096","iter_0056000","7ddf491843e3d41e031b000aecb2231dc0459a87"],["fineweb-edu-1.4t-300B-4096","iter_0052000","d0ff28e16e93ae3389bda14fb139e5ccce14d008"],["fineweb-edu-1.4t-300B-4096","iter_0028000","4c0ed8a23be867b36cd3a04332fa4f134c714d07"],["hplt-2.0-300B-4096","iter_0070000","08ee7e9829a93e46b9b6371e30b2146d2306ca82"],["hplt-2.0-300B-4096","iter_0042000","b159d6e1e084d05d6848a26188c919f7c6894264"]]
def inspect(item):
    slug, tag, sha = item
    repo = PREFIX + slug
    path = '/api/models/' + repo
    history = read(path + '/commits/' + sha)
    data = read(path + '/revision/' + sha + '?blobs=true')
    cfg = read('/' + repo + '/resolve/' + sha + '/config.json')
    print('FILES',slug,tag,[(v['rfilename'],v.get('size')) for v in data['siblings']],cfg.get('_name_or_path','').split('/')[-1], flush=True)
    print('CHAIN',slug,tag,len(history),[(x['id'],x['title'][:80]) for x in history[:3]],flush=True)
    return [repo,tag,sha,history,data,cfg]

def main():
    with ThreadPoolExecutor(4) as pool:
        evidence = list(pool.map(inspect, gaps))
    extra={}
    for slug in sorted(set(row[0] for row in gaps)):
        repo=PREFIX + slug
        path='/api/models/' + repo
        refs=read(path+'/refs')
        known=set(x['targetCommit'] for k in ('branches','tags') for x in refs.get(k,[]))
        def chain(sha):
            return read(path+'/commits/'+sha)
        with ThreadPoolExecutor(4) as pool:
            chains=list(pool.map(chain,sorted(known)))
        missing={x['id'] for chain0 in chains for x in chain0}-known
        print('EXTRA',repo,len(missing),flush=True)
        assert len(missing)<250
        for sha in sorted(missing):
            files=read(path+'/revision/'+sha+'?blobs=true')['siblings']
            large=[v for v in files if v.get('size',0)>50000000]
            if not large:continue
            cfg=read('/'+repo+'/resolve/'+sha+'/config.json')
            print('HISTORY_WEIGHT',repo,sha,cfg.get('_name_or_path',''),large,flush=True)
            extra[sha]=[repo,files,cfg]
    Path('history.json').write_text(json.dumps(dict(evidence=evidence,extra=extra),indent=2))

if __name__=='__main__':main()
