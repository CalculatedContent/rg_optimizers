"""Fetch or reuse pinned original inputs, restore the 20k checkpoint, and verify the four anchors."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_blob(dest,entry,local=None):
    if dest.exists() and digest(dest)==entry["sha256"]:
        return
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as f:
        temp=Path(f.name)
    try:
        if local:
            shutil.copyfile(local,temp)
        else:
            with urllib.request.urlopen(entry["url"],timeout=120) as response,temp.open("wb") as out:
                shutil.copyfileobj(response,out)
        if digest(temp)!=entry["sha256"]:
            raise ValueError(f"Unexpected SHA-256 for {dest.name}")
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)


def prepare(work,checkpoint,inputs):
    record=json.loads((HERE/"sources.json").read_text())
    archive=HERE/"frozen_training_code.zip"
    if digest(archive)!=record["frozen_training_code_sha256"]:
        raise ValueError("Frozen code ZIP digest mismatch")
    source=work/"source";source.mkdir(parents=True,exist_ok=True)
    with ZipFile(archive) as z:
        for member in z.namelist():
            dest=(source/member).resolve()
            if not dest.is_relative_to(source.resolve()): raise ValueError(member)
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(z.read(member))
    cache=work/"cache"
    require_blob(cache/"seed_1342_checkpoints.zip",record["checkpoint"],checkpoint)
    entry=record["original_study_inputs"];package=cache/"experiment_inputs.zip"
    require_blob(package,entry,inputs)
    member=entry["corpus_member"]
    with ZipFile(package) as z:
        corpus=z.read(member)
    if hashlib.sha256(corpus).hexdigest()!=entry["corpus_sha256"]:
        raise ValueError("Frozen input text digest mismatch")
    dest=source/"2026-11-24_five_seeds"/member
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(corpus)
    return source,cache


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=Path('replay'),help='Directory for source, inputs and new measurements.')
    p.add_argument('--checkpoint',type=Path,help='Original seed_1342 checkpoints.zip for offline use.')
    p.add_argument('--study-inputs',type=Path,help='Original five-seed experiment_inputs.zip for offline use.')
    p.add_argument('--prepare-only',action='store_true',help='Verify and stage frozen inputs, then stop before training.')
    args=p.parse_args();source,cache=prepare(args.work.resolve(),args.checkpoint,args.study_inputs)
    if args.prepare_only: return
    out=args.work.resolve()/'recovered';out.mkdir(parents=True,exist_ok=True)
    subprocess.run([sys.executable,str(HERE/'replay_branch.py'),'--source',str(source),'--manifest',str(HERE/'parent_manifest.json'),
                    '--cache',str(cache),'--out',str(out)],check=True)
    subprocess.run([sys.executable,str(HERE/'check_profiles.py'),'--root',str(out)],check=True)
    subprocess.run([sys.executable,str(HERE/'inspect_qkv.py'),'--spectra',str(out/'qkv_spectra_50.npz'),
                    '--output',str(out/'qkv_cutoff_by_removal_21000.csv')],check=True)


if __name__=='__main__':main()
