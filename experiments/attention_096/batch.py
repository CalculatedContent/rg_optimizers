"""Add QK and VO to versioned copies. No native fitting, checkpoint execution, training or PPL evaluation."""
from products import *
DATA='charlesmartin14/weightwatcher-pretraining-ladders'
BASE='https://huggingface.co/datasets/'+DATA+'/resolve/'
PREFIX='ww_standard/minder_optimized_full/52686995897'
PLAN_REV='10835ae07036cd1ce7832538df03d99ba46ebfcd'
PLAN_SHA='4088c1b885ed81bc67dad4e4351d8da1bfbcc04739f8f51c5e1ff11b2ae1c310'
def plan():
    raw=grab(BASE+PLAN_REV+'/'+PREFIX+'/plan.json')
    assert sha(raw)==PLAN_SHA
    obj=json.loads(raw)
    return [r for r in obj['rows'] if not r.get('gap') and not r.get('alias_of')]
def inventory():
    from huggingface_hub import HfApi
    api=HfApi(token=False)
    rev=api.dataset_info(DATA).sha
    root=PREFIX+'/returns'
    avail=set(a.path for a in api.list_repo_tree(DATA,repo_type='dataset',revision=rev,path_in_repo=root,recursive=True))
    return rev,avail
def key(r):return f"{PREFIX}/returns/{r['model']}/{r['index']}.zip"
def work(selection):
    out=Path('result');out.mkdir(exist_ok=True)
    if selection.startswith('m'):
        num=int(selection[1:])
        rev,have=inventory()
        rows=[r for i,r in enumerate(plan()) if i%48==num]
        jobs=[(minder_spec(r),r) for r in rows]
    else:
        num=int(selection[1:])
        jobs=[(r,None) for i,r in enumerate(json.loads(Path('source.json').read_text())) if i%96==num]
    parts=[];native_frames=[];status=[]
    for r,ck in jobs:
        label={'revision':r['revision'],'repo':r['repo'],'id':r['id']}
        try:
            if ck is not None:
                if key(ck) not in have:
                    status.append(dict(label,state='no_native_return',native_revision=rev))
                    print('Missing source return',r['id'],flush=True);continue
                raw=grab(BASE+rev+'/'+key(ck))
                original,ppl=native(ck,raw)
                label.update(native_revision=rev,return_sha256=sha(raw),ppl=ppl)
            with tempfile.TemporaryDirectory() as cache:
                h=process(r,cache,threads=3)
            assert not h.error.astype(bool).any()
            assert set(h.pair)=={'QK','VO'}
            if ck is not None:
                merged=merge_minder(ck,raw,h)
                assert merged[original.columns].equals(original)
                native_frames.append(merged)
            parts.append(h)
            status.append(dict(label,state='ok',products=len(h),eligible=int(h.eligible.sum())))
            print('Count',r['id'],len(h),flush=True)
        except Exception as e:
            status.append(dict(label,state='failed',reason=type(e).__name__))
            print('Failed',r['id'],type(e).__name__,flush=True)
    assert len(status)==len(jobs)
    if parts:
        frame=pd.concat(parts,ignore_index=True)
        assert not frame.duplicated(['id','block','head','kv','pair']).any()
        frame.to_parquet(out/'products.parquet',compression='zstd',index=False)
    if native_frames:
        df=pd.concat(native_frames,ignore_index=True)
        df.to_parquet(out/'metrics_merged.parquet',compression='zstd',index=False)
    (out/'coverage.json').write_text(json.dumps(status,indent=2))
    print('Status',pd.Series([r['state'] for r in status]).value_counts().to_dict())
    if not parts:raise RuntimeError('No usable products')
def save(selection):
    from huggingface_hub import HfApi,CommitOperationAdd
    api=HfApi(token=os.environ['HF_TOKEN'])
    base=f"ww_standard/attention_096/{os.environ['GITHUB_RUN_ID']}/attempt-{os.environ['GITHUB_RUN_ATTEMPT']}/{selection}/"
    files=sorted(Path('result').glob('*'))
    assert {p.name for p in files}<=set(['coverage.json','products.parquet','metrics_merged.parquet']) and len(files)>1
    manifest={base+p.name:sha(p.read_bytes()) for p in files}
    for i in range(8):
        try:
            rev=api.dataset_info(DATA).sha
            if not api.file_exists(DATA,base+'coverage.json',revision=rev,repo_type='dataset'):
                ops=[CommitOperationAdd(path_in_repo=base+p.name,path_or_fileobj=str(p)) for p in files]
                rev=api.create_commit(repo_id=DATA,repo_type='dataset',operations=ops,commit_message='QK and VO only, WW 0.9.6 '+selection,parent_commit=rev).oid
            for k,v in manifest.items():assert sha(grab(BASE+rev+'/'+k))==v
            print('Verified',base,rev,flush=True);break
        except AssertionError:raise
        except Exception as e:
            if i==7:raise
            print('Retry',type(e).__name__,flush=True)
            time.sleep(min(180,10*2**i)+int(selection[1:])%11)
    if any(x['state']=='failed' for x in json.loads(Path('result/coverage.json').read_text())):
        raise RuntimeError('Partial output saved. See coverage.json.')
if __name__=='__main__':
    mode,selection=sys.argv[1:]
    assert re.fullmatch('[mp][0-9]{1,2}',selection)
    {'measure':work,'store':save}[mode](selection)
