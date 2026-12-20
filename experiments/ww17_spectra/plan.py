"""Resolve all requested Hugging Face models before any worker downloads weights."""
import json
import os
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor
from weights import resolve

ROOT = Path(__file__).parent
MODELS = json.loads((ROOT / "models.json").read_text())


def plan(outdir, selection):
    groups = {"scale":"new.json", "hybrid":"hybrid.json"}
    if selection in groups:
        keys = list(json.loads((ROOT / groups[selection]).read_text()))
    else:
        keys = list(MODELS) if selection == "all" else selection.split(",")
    revisions = json.loads((ROOT / "revisions.json").read_text())
    assert len(set(keys)) == len(keys) and set(keys) <= set(MODELS)
    outdir.mkdir(parents=True, exist_ok=True)
    plans, matrix = {}, []

    def pin(key):
        try:
            meta = resolve(MODELS[key], revisions[key])
            if selection in groups:
                if not all(name.endswith(".safetensors") and name in meta["sha256"] and
                           meta["sizes"][name] > 0 for name in meta["files"]):
                    raise ValueError("Expected verifiable safetensors shards")
            return meta
        except Exception as error:
            return {"error": str(error)}

    with ThreadPoolExecutor(3) as pool:
        for key, data in zip(keys, pool.map(pin, keys)):
            plans[key] = {"repo": MODELS[key], **data}
            if "error" in data:
                print("::error::", key, data["error"], flush=True)
                continue
            files = data["files"]
            print(key, data["sha"], len(files), sum(data["sizes"].values()), flush=True)
            # Bound job count on the many small MoE files. Large shards run separately.
            per_job = 3 if key in ("moonlight","moon-instruct") else 1
            for i in range(0, len(files), per_job):
                matrix.append({"key":key, "start":i, "count":min(per_job,len(files)-i)})
    def priority(row):
        # Decoder matrices are mostly near the end of the Qwen4 checkpoint.
        i = row["start"]
        if row["key"] == "q4-35b":
            return i < 10, len(plans["q4-35b"]["files"]) - 1 - i, True
        return False, i, row["key"] not in ("kimi-48b", "q25-72b")

    matrix.sort(key=priority)
    (outdir / "models.lock.json").write_text(json.dumps(plans, indent=2) + "\n")
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            print("matrix=" + json.dumps({"include":matrix},separators=(",",":")), file=f)
    if not matrix:
        raise RuntimeError("Could not pin any model")


if __name__ == "__main__":
    plan(Path(sys.argv[1]), sys.argv[2] if len(sys.argv)>2 else "all")
