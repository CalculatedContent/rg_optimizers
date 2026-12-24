"""Paired context sensitivity check on the original weights and exactly the same scored IDs.
For each window we replace the preceding unscored token with the model BOS.
"""
import csv,gzip,json,sys,traceback,tempfile,time
from pathlib import Path
from measure import native_load,score

def run(model,shard,n):
    assert model.startswith(('ettin-decoder-','OpenELM-'))
    out=Path('out')/model; out.mkdir(parents=True,exist_ok=True)
    rows=[q for q in csv.DictReader(open('plan.csv')) if q['model']==model]
    for r in rows[shard::n]:
        r['step']=int(r['step'])
        for attempt in range(3):
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    if model.startswith('OpenELM-'):
                        import openelm
                        m,tok=openelm.load(r, Path(tmp))
                        assert tok.bos_token_id==1
                    else:
                        m,tok,_=native_load(r,Path(tmp))
                        assert tok.bos_token_id==50281
                    z=score(m,tok,bos=True)
                    del m
                with gzip.open(out/(str(r['step'])+'.bos.gz'),'wt') as f:json.dump(r|z,f,allow_nan=False)
                print('BOS',model,r['step'],z['ppl'],flush=True)
                break
            except Exception:
                traceback.print_exc()
                if attempt==2:(out/(r['tag']+'.error.txt')).write_text(traceback.format_exc()[-1500:])
                time.sleep(4)
    (out/('done-%s'%shard)).write_text(model)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
