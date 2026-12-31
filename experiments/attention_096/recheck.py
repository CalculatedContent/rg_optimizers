"""Recompute only QK and VO for archived extra layers lacking saved spectra."""
from batch import save
from products import process, Path, pd, tempfile, sys, re, json
def run(shard):
    plan=json.loads(Path('expanded_plan.json').read_text())
    original=json.loads(Path('source.json').read_text())
    ranges={(x['id'],b) for x in original for b in x['missing']}
    tasks={(x['id'],b) for x in plan for b in x['missing']}
    assert not ranges.intersection(tasks)
    assert len(tasks)==sum(len(x['missing']) for x in plan)==2367
    assert len({x['id'] for x in plan})==len(plan)==206
    status=[];frames=[];out=Path('result');out.mkdir(exist_ok=True)
    for i,r in enumerate(plan):
        if i%12!=int(shard[1:]):continue
        tag={k:r[k] for k in ['id','repo','revision']}
        try:
            assert r['repo'].startswith(('HuggingFaceTB/SmolLM2-','pico-lm/','open-sci/'))
            with tempfile.TemporaryDirectory() as tmp:
                df=process(r,tmp,threads=3)
            assert not df.error.astype(bool).any() and set(df.pair)=={'QK','VO'}
            assert set(df.block)==set(r['missing'])
            frames.append(df)
            status.append(dict(tag,state='ok',products=len(df),eligible=int(df.eligible.sum())))
            print('Measured',r['id'],len(df),flush=True)
        except Exception as e:
            status.append(dict(tag,state='failed',reason=type(e).__name__))
            print('Failed',r['id'],type(e).__name__,flush=True)
    assert len(status)==len(plan[int(shard[1:])::12])
    (out/'coverage.json').write_text(json.dumps(status,indent=2))
    assert frames
    result=pd.concat(frames,ignore_index=True)
    assert not result.duplicated(['id','block','head','pair']).any()
    result.to_parquet(out/'products.parquet',index=False,compression='zstd')
if __name__=='__main__':
    mode,shard=sys.argv[1:]
    assert re.fullmatch('p(?:[0-9]|1[01])',shard)
    {'measure':run,'store':save}[mode](shard)
