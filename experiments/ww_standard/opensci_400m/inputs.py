"""Recover and authenticate all 16 shards of eight Open-Sci 400M training series."""
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

REPO = "CalculatedContent/rg_optimizers"
RUN = 52241503237
SHA = "c57e8827410311d1073e6b6c2602844e54b3f26d"
HF_REPO = "charlesmartin14/weightwatcher-pretraining-ladders"
PREFIX = f"ww_standard/opensci_400m/{RUN}-1/collection"
ROOT = Path("work")


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def api(route):
    for i in range(4):
        try:
            return subprocess.check_output(["gh","api",f"repos/{REPO}/actions/{route}"], timeout=150)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            if i == 3:
                raise
            time.sleep(3 * 2**i)


def load_zip(artifact_id, sha, target):
    archive = api(f"artifacts/{int(artifact_id)}/zip")
    assert hashlib.sha256(archive).hexdigest() == sha, "GitHub archive digest mismatch"
    with tempfile.TemporaryFile() as tmp:
        tmp.write(archive)
        with zipfile.ZipFile(tmp) as z:
            for m in z.infolist():
                p = Path(m.filename)
                assert not p.is_absolute() and '..' not in p.parts
                if m.is_dir():
                    continue
                f = target / p
                f.parent.mkdir(parents=True, exist_ok=True)
                with z.open(m) as src, f.open("xb") as out:
                    shutil.copyfileobj(src,out)


def verify_manifest(root, manifest):
    paths = set()
    for line in manifest.read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        assert '..' not in Path(name).parts and not Path(name).is_absolute()
        file = root / name
        assert file not in paths and digest(file) == sha, name
        paths.add(file)
    return paths


def download():
    ROOT.mkdir(exist_ok=False)
    for _ in range(12):
        run = json.loads(api(f"runs/{RUN}"))
        if run["status"] == "completed":
            break
        time.sleep(5)
    assert run["head_sha"] == SHA and run["status"] == "completed" and run["run_attempt"] == 1
    items = json.loads(api(f"runs/{RUN}/artifacts?per_page=100"))["artifacts"]
    selected = {a["name"]: a for a in items if a["name"].startswith("checkpoint-")}
    assert set(selected) == {f"checkpoint-{i}" for i in range(16)}
    artifacts = []
    for i in range(16):
        a = selected[f"checkpoint-{i}"]
        assert not a["expired"] and a["workflow_run"]["head_sha"] == SHA
        filehash = a["digest"].removeprefix("sha256:")
        load_zip(a["id"], filehash, ROOT)
        files = verify_manifest(ROOT, ROOT / f"manifest-{i}.sha256")
        assert ROOT / f"environment-{i}.txt" in files
        artifacts.append(dict(shard=i, id=a["id"], sha256=filehash, files=len(files)))
        print("Verified artifact", i, a["id"], len(files), flush=True)
    receipt = dict(measurement_run=RUN,commit=SHA,artifacts=artifacts,
                   plan_sha256=digest(Path('plan.json')),inventory_run=52241196222,history_run=52241349481)
    (ROOT/"provenance.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__ == "__main__":
    download()
