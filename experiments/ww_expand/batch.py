"""Evaluate disjoint pinned revisions. Outputs include spectra, raw fits, and per-window NLL."""
import os,csv,gzip,json,shutil,sys,tempfile,traceback,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import measure
def run():
    tag,shard,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
    rows=list(csv.DictReader(open(tag+'.csv')))
    dest=Path('out');dest.mkdir(exist_ok=True)
    shutil.copy('environment.txt',dest)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(abs,[-1,-2,-3]))
        for row in rows[shard::n]:
            row['step']=int(row['step'])
            out=dest/row['model'];out.mkdir(exist_ok=True)
            stem=out/str(row['step'])
            for attempt in range(3):
                try:
                    with tempfile.TemporaryDirectory() as folder:
                        data=measure.one(row.copy(),Path(folder),pool)
                    payload=json.dumps(data,allow_nan=False).encode()
                    with gzip.open(stem.with_suffix('.json.gz'),'wb',compresslevel=4) as f:f.write(payload)
                    print('PASS',row['model'],row['step'],len(data['fits']),data['ppl'])
                    break
                except Exception as e:
                    traceback.print_exc()
                    if isinstance(e,(AssertionError,ImportError,KeyError,ValueError,AttributeError,TypeError)) or attempt==2:
                        stem.with_suffix('.error.txt').write_text(traceback.format_exc()[-2400:]);break
                    time.sleep(5*(attempt+1))
if __name__=='__main__':run()
