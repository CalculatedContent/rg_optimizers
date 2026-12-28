"""Save derived data under a run-specific path. Verify the pinned HF revision."""
import hashlib
import json
import os
import time
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
from inputs import HF_REPO, PREFIX, RUN, digest, verify_manifest


def publish():
    api = HfApi(token=os.environ["HF_TOKEN"])
    root = Path("release")
    assert verify_manifest(root,root/"SHA256SUMS") == {p for p in root.rglob("*") if p.is_file() and p!=root/"SHA256SUMS"}
    expected = {f"{PREFIX}/{f.relative_to(root)}":f for f in root.rglob("*") if f.is_file()}
    assert len([x for x in expected if x.endswith("/metrics.parquet")]) == 8
    existing = api.repo_info(repo_id=HF_REPO, repo_type="dataset")
    previous = {x.rfilename for x in existing.siblings or [] if x.rfilename.startswith(PREFIX+"/")}
    if previous:
        assert previous == set(expected), "Existing path is incomplete. Inspect it before writing again."
        revision = existing.sha
    else:
        saved = api.upload_folder(repo_id=HF_REPO,repo_type="dataset",folder_path=str(root),
                                  path_in_repo=PREFIX,commit_message=f"Archive Open-Sci 400M eight trajectories from {RUN}")
        revision = saved.oid
    print("HF_SAVED",revision,PREFIX,flush=True)
    entries = list(api.list_repo_tree(repo_id=HF_REPO, repo_type="dataset", path_in_repo=PREFIX,
                                      recursive=True, revision=revision))
    remote = {f.path:f for f in entries if hasattr(f,"blob_id")}
    assert set(remote)==set(expected), (set(expected)-set(remote), set(remote)-set(expected))
    read_back = 0
    for path, local in expected.items():
        item = remote[path]
        assert item.size == local.stat().st_size, path
        if item.lfs:
            assert digest(local) == item.lfs.sha256, path
        else:
            h = hashlib.sha1(b"blob %d\0" % item.size + local.read_bytes()).hexdigest()
            assert h == item.blob_id, path
        if local.name in ("SHA256SUMS","metrics.parquet","records.jsonl","checkpoints.zip","results.zip","averages.pdf","summary.csv"):
            for attempt in range(3):
                try:
                    data = Path(hf_hub_download(repo_id=HF_REPO,filename=path,repo_type="dataset",revision=revision))
                    assert digest(data) == digest(local), path
                    break
                except OSError:
                    if attempt==2:
                        raise
                    time.sleep(3)
            read_back += 1
    url = f"https://huggingface.co/datasets/{HF_REPO}/tree/{revision}/{PREFIX}"
    print("HF_VERIFIED",revision,len(expected),"files",read_back,"read back",flush=True)
    proof = dict(repository=HF_REPO, path=PREFIX,sha=revision,
                 files=len(expected),downloaded_checksums=read_back,
                 manifest_sha256=digest(root/"SHA256SUMS"),url=url)
    Path("huggingface.json").write_text(json.dumps(proof,indent=2)+"\n")
    doc = Path("README.md")
    doc.write_text(doc.read_text().replace(f"https://huggingface.co/datasets/{HF_REPO}/tree/main/{PREFIX}",url))


if __name__ == "__main__":
    publish()
