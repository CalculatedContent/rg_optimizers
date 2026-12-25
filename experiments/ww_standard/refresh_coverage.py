"""Rebuild the coverage tables from verified Actions archives without running models."""
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
import zipfile
from types import SimpleNamespace

import coverage_report

REPO = "CalculatedContent/rg_optimizers"
BRANCH = "experiment/ww-ladders-1224-all"
BASE = "experiments/ww_standard"
PLANS = Path(__file__).resolve().parent


def api(path, stream=None):
    for attempt in range(3):
        if stream:
            stream.seek(0)
            stream.truncate()
        res = subprocess.run(["gh", "api", f"repos/{REPO}/{path}"],
                             stdout=stream or subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode == 0:
            return None if stream else json.loads(res.stdout)
        if attempt == 2:
            raise RuntimeError(f"{path} failed: {res.stderr.decode()[:200]}")
        time.sleep(3)


def unpack(archive, expected, folder):
    archive.seek(0)
    if "sha256:" + hashlib.file_digest(archive, "sha256").hexdigest() != expected:
        raise ValueError("Artifact digest mismatch")
    with zipfile.ZipFile(archive) as bundle:
        members = [m.filename for m in bundle.infolist() if not m.is_dir()]
        checks = {}
        for line in bundle.read("SHA256SUMS").decode().splitlines():
            h, path = line.split("  ./", 1)
            if not re.fullmatch("[0-9a-f]{64}", h) or path in checks:
                raise ValueError("Invalid checksum manifest")
            checks[path] = h
        if len(set(members)) != len(members) or set(members) != set(checks) | {"SHA256SUMS"}:
            raise ValueError("Unexpected archive entries")
        for name, digest in checks.items():
            save = re.fullmatch(r"[0-9]+/(record\.json|metrics\.parquet)", name)
            h = hashlib.sha256()
            with bundle.open(name) as src:
                if save:
                    dest = folder / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    data = src.read()
                    h.update(data)
                    dest.write_bytes(data)
                else:
                    for buf in iter(lambda: src.read(1048576), b""):
                        h.update(buf)
            if h.hexdigest() != digest:
                raise ValueError(f"Checksum mismatch in {name}")


def inspect_run(row, raw):
    rid = row["run_id"]
    if not rid.isdigit():
        raise ValueError("Invalid run ID")
    attempt = int(row.get("attempt") or 1)
    key = f"{rid}-{attempt}"
    r = api(f"actions/runs/{rid}")
    if (r["head_sha"], r["head_branch"], r["id"], r["workflow_id"]) != (
            row["commit"], BRANCH, int(rid), 467372714):
        raise ValueError(f"Wrong workflow or commit for {rid}")
    state = {"state": r["conclusion"] or r["status"], "saved": False}
    if r["status"] != "completed":
        return state
    artifacts = api(f"actions/runs/{rid}/artifacts?name=collection-{key}")["artifacts"]
    if not artifacts:
        return state
    artifact, = artifacts
    if artifact["expired"] or artifact["name"] != f"collection-{key}":
        raise ValueError(f"Invalid archive for {rid}")
    with tempfile.TemporaryFile() as buf:
        api(f"actions/artifacts/{artifact['id']}/zip", buf)
        unpack(buf, artifact["digest"], raw/key)
    state["digest"] = artifact["digest"]
    # A branch prepared at the original SHA does not yet contain any results.
    try:
        f = api(f"contents/{BASE}/results/{key}/summary.csv?ref=results%2Fww-standard-{key}")
        state["saved"] = bool(f.get("sha") and f.get("size"))
    except RuntimeError:
        print("No confirmed summary file for", key)
    return state


def main():
    with tempfile.TemporaryDirectory() as d:
        raw = Path(d)
        states = {}
        for name in ("runs.csv", "restarts.csv"):
            with (PLANS/name).open() as fp:
                for row in csv.DictReader(fp):
                    rid = row["run_id"]
                    if rid in states:
                        raise ValueError("Duplicate run ID")
                    states[rid] = inspect_run(row,raw)
                    print(row["batch"],rid,states[rid],flush=True)
        (raw/"run_states.json").write_text(json.dumps(states))
        coverage_report.main(SimpleNamespace(plans=PLANS, raw=raw, out=PLANS, restart=PLANS/"restarts.csv"))


if __name__ == "__main__":
    main()
