"""Recover and authenticate the original C4 collection and the seven new series."""
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

REPO = "CalculatedContent/rg_optimizers"
RUN = 52228680904
SHA = "2f8f262ae1c3d09807cf1596c2f5b46353274163"
C4_RUN = 52224750812
C4_ARTIFACT = 18020734935
C4_DIGEST = "79795a9bcd1ba614d7cb7cefa48f9b319ac124f4ef6f0891534fe91b65ab9970"
HF_REPO = "charlesmartin14/weightwatcher-pretraining-ladders"
PREFIX = f"ww_standard/opensci_130m_seven/{RUN}-1/collection"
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
    assert set(selected) == {f"checkpoint-{i}" for i in range(14)}
    artifacts = []
    for i in range(14):
        a = selected[f"checkpoint-{i}"]
        assert not a["expired"] and a["workflow_run"]["head_sha"] == SHA
        filehash = a["digest"].removeprefix("sha256:")
        load_zip(a["id"], filehash, ROOT)
        files = verify_manifest(ROOT, ROOT / f"manifest-{i}.sha256")
        assert ROOT / f"environment-{i}.txt" in files
        artifacts.append(dict(shard=i, id=a["id"], sha256=filehash, files=len(files)))
        print("Verified artifact", i, a["id"], len(files), flush=True)
    load_zip(C4_ARTIFACT, C4_DIGEST, ROOT/"c4")
    verify_manifest(ROOT/"c4", ROOT/"c4/SHA256SUMS")
    receipt = dict(measurement_run=RUN, commit=SHA, artifacts=artifacts, previous_run=C4_RUN,
                   previous_artifact=C4_ARTIFACT, previous_digest=C4_DIGEST)
    (ROOT/"provenance.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__ == "__main__":
    download()
