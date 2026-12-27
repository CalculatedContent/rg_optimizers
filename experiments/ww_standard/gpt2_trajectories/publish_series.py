"""Publish only results and verify the pinned remote manifest and all remote object digests."""
import hashlib
import os
from huggingface_hub import HfApi
from prepare import DATA, PREFIX, OUT, sha
OUT = OUT.parent / "series"
PREFIX = PREFIX + "/series"
api=HfApi(token=os.environ['HF_TOKEN'])
files={PREFIX+'/'+p.relative_to(OUT).as_posix():p for p in OUT.rglob('*') if p.is_file()}
assert files and all(not p.is_symlink() and p.suffix in ['.csv','.json','.md','.txt','.parquet','.npy',''] for p in files.values())
receipt=api.upload_folder(repo_id=DATA,repo_type='dataset',folder_path=OUT,path_in_repo=PREFIX,
                          commit_message='GPT2 training runs and per-checkpoint WeightWatcher records')
print('HF_REVISION',receipt.oid,flush=True)
objects={item.path:item for item in api.list_repo_tree(DATA,repo_type='dataset',revision=receipt.oid,
         path_in_repo=PREFIX,recursive=True) if item.path in files}
assert set(objects)==set(files)
for path,p in files.items():
    f=objects[path]
    assert f.size==p.stat().st_size
    if f.lfs:
        assert sha(p)==f.lfs.sha256,path
    else:
        assert hashlib.sha1(f'blob {f.size}\0'.encode()+p.read_bytes()).hexdigest()==f.blob_id,path
print('VERIFIED',len(files),DATA,PREFIX)
