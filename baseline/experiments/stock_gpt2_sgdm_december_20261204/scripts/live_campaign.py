"""Inspect campaign records and live PIDs without initializing a TPU runtime."""
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from campaign import campaign_supervisor_alive, read_json, run_supervisor_alive, source_hashes


def live_campaign(work):
    active = []
    for record in (work / "campaigns").glob("*/CAMPAIGN_LAUNCH.json"):
        root = record.parent
        if campaign_supervisor_alive(root):
            active.append((root.name, "campaign"))
        else:
            run = read_json(root / "CAMPAIGN_STATUS.json", {}).get("active_run")
            if run and run_supervisor_alive(Path(run)):
                active.append((root.name, "run"))
    if len(active) > 1:
        raise SystemExit("Multiple live campaigns: " + ", ".join(name for name, _ in active))
    return active[0] if active else ("", "")


def inspect(work, mount, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", name):
        raise SystemExit("Supply an existing campaign ID.")
    root = work / "campaigns" / name
    manifest = read_json(root / "CAMPAIGN.json")
    if not manifest:
        raise SystemExit(f"No campaign manifest at {root}")
    state = read_json(root / "CAMPAIGN_STATUS.json", {})
    print(f"Campaign {name} | {state.get('status')} | supervisor live: {campaign_supervisor_alive(root)}")
    print("Training source:", manifest["source_sha"], "| pinned file hashes match:", source_hashes() == manifest["source_hashes"])
    if state.get("error"):
        print(state["error"])
    path = state.get("active_run")
    if not path and state.get("last_completed_run"):
        path = root / "runs" / state["last_completed_run"]
    if not path:
        return
    run = Path(path).resolve()
    print("Run:", run, flush=True)
    target = run if run.exists() else root
    actual = subprocess.check_output(["findmnt", "-n", "-o", "TARGET", "-T", str(target)], text=True).strip()
    if actual != str(mount.resolve()):
        raise SystemExit(f"Expected mount {mount}; found {actual}")
    subprocess.run(["df", "-hT", str(target)], check=True)
    proof = read_json(run / "PREFLIGHT.json")
    if not proof:
        print("Waiting for the run's hardware preflight record.")
        return
    tpu, env = proof["tpu"], proof["environment"]
    print("Hardware preflight:", proof["status"], "| TPU chips (global / addressable):", tpu["global_devices"], "/", tpu["addressable_devices"])
    print("Python:", env["python"], "| PyTorch/XLA:", env["packages"]["torch-xla"], "| WeightWatcher:", env["packages"]["weightwatcher"])
    launch = read_json(run / "LAUNCH.json")
    if launch:
        code = ("import json; from importlib.metadata import distribution; "
                "print(json.loads(distribution('weightwatcher').read_text('direct_url.json'))['vcs_info']['commit_id'])")
        installed = subprocess.check_output([launch["python"], "-c", code], text=True).strip()
        print("Installed WeightWatcher Git commit:", installed)
        pin = re.search(r"^weightwatcher @ git\+.+@([0-9a-f]{40})$", (HERE / "requirements-cpu.txt").read_text(), re.M)
        if not pin or installed != pin.group(1):
            raise SystemExit("WeightWatcher differs from the pinned Git revision.")
        config = read_json(Path(launch["config"]))
        print("Candidate:", config["candidate_id"], "| momentum:", config["momentum"], "| peak LR:", config["peak_lr"])
    last = None
    metrics = run / "metrics.jsonl"
    if metrics.is_file():
        with metrics.open("rb") as rows:
            for line in rows:
                if line.endswith(b"\n"):
                    event = json.loads(line)
                    if event.get("kind") == "train":
                        last = event
    print("Latest optimizer update on disk:", {k: last.get(k) for k in ("step", "tokens_seen", "train_nll")} if last else "pending")
    receipt = read_json(run / "checkpoints/latest.json", {})
    checkpoint = run / "checkpoints/latest.pt"
    print("Checkpoint:", f"step {receipt['step']}, {checkpoint.stat().st_size:,} bytes" if receipt and checkpoint.is_file() else "pending")
    layers = run / "tracking/layers.csv"
    if layers.is_file():
        with layers.open(newline="") as handle:
            print("WeightWatcher layer rows on disk:", sum(1 for _ in csv.DictReader(handle)))
    else:
        print("WeightWatcher CSV: pending")


if __name__ == "__main__":
    action, folder = sys.argv[1:3]
    work = Path(folder)
    if action == "find":
        print(" ".join(live_campaign(work)).strip())
    elif action == "verify":
        name = sys.argv[4] if len(sys.argv) > 4 else live_campaign(work)[0] or read_json(work / "LATEST_CAMPAIGN.json", {}).get("campaign_id", "")
        inspect(work, Path(sys.argv[3]), name)
