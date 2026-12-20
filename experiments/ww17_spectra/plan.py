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
    keys = list(MODELS) if selection == "all" else selection.split(",")
    assert len(set(keys)) == len(keys) and set(keys) <= set(MODELS)
    outdir.mkdir(parents=True, exist_ok=True)
    plans, matrix = {}, []

    def pin(key):
        try:
            return resolve(MODELS[key], json.loads((ROOT / "revisions.json").read_text())[key])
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
            per_job = 3 if key == "moonlight" else 1
            for i in range(0, len(files), per_job):
                matrix.append({"key":key, "start":i, "count":min(per_job,len(files)-i)})
    matrix.sort(key=lambda row: (row["key"] not in ("pythia-12b","pythia-6p9b","qwen","moonlight"),row["start"]))
    (outdir / "models.lock.json").write_text(json.dumps(plans, indent=2) + "\n")
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            print("matrix=" + json.dumps({"include":matrix},separators=(",",":")), file=f)
    if not matrix:
        raise RuntimeError("Could not pin any model")


if __name__ == "__main__":
    plan(Path(sys.argv[1]), sys.argv[2] if len(sys.argv)>2 else "all")
