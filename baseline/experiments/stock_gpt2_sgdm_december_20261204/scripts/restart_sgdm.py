"""Hand the existing eight-chip host from the December sweep to a fresh, fixed or focused SGDM experiment."""
import argparse
from dataclasses import replace
import fcntl
from importlib import metadata
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import campaign
import launch
import tune
from config import TrainingConfig
from preflight import check_output, check_versions, source_checks
from live_campaign import live_campaign

OLD_CAMPAIGN = "sgdm-20261204-062445-05dec4"
CONFIG = HERE / "configs/single-full.json"
MOUNT = Path("/mnt/disks/rg-data")


def stop_sweep(work, replacement):
    name, _ = live_campaign(work)
    if name == replacement:
        return  # The campaign may adopt its own surviving run supervisor on resume.
    if name and name != OLD_CAMPAIGN:
        raise RuntimeError(f"Another campaign owns this host: {name}")
    root = work / "campaigns" / OLD_CAMPAIGN
    if campaign.campaign_supervisor_alive(root):
        record = launch.read_json(root / "CAMPAIGN_LAUNCH.json")
        try:
            os.kill(record["supervisor_pid"], signal.SIGTERM)
        except ProcessLookupError:
            pass
        while campaign.campaign_supervisor_alive(root):
            time.sleep(3)
    # A run supervisor can outlive its campaign. Only signal a matching launch record.
    for record in (root / "runs").glob("*/*/LAUNCH.json"):
        run = record.parent
        campaign._stop_supervisor(run)
        while campaign.run_supervisor_alive(run):
            time.sleep(3)


def seed_cache(work, config):
    from dataset import load_manifest, required_names
    cache = work / "fineweb"
    cache.mkdir(exist_ok=True)
    previous = MOUNT / "benchmark-fineweb10B-889765ea"
    for name in required_names(load_manifest(), config.budget_tokens):
        source, dest = previous / name, cache / name
        if source.is_file() and not dest.exists():
            os.link(source, dest)
    # The campaign hashes every linked shard and downloads missing/corrupt ones.


def make_plan(profile, root, work, config, revision, ww_commit):
    full = dict(tune.DEFAULT_STAGES[-1], stop_at_target=False)
    candidates, stages = [config], [full]
    if profile == "grid":
        candidates = []
        for lr in (0.1, 0.2):
            for momentum in (0.9, 0.95):
                label = f"sgdm-b64-lr{lr:g}-m{momentum:g}".replace(".", "p")
                candidates.append(replace(config, candidate_id=label, peak_lr=lr, momentum=momentum))
        refine = dict(tune.DEFAULT_STAGES[1], budget_tokens=268_435_456,
                      eval_interval_tokens=67_108_864, checkpoint_interval_tokens=134_217_728,
                      spectral_interval_tokens=134_217_728)
        stages = [refine, full]
    first = stages[0]["stage_id"]
    manifest = {"schema_version": 1, "campaign_id": root.name, "mode": "production",
                "campaign_dir": str(root), "data_dir": str(work / "fineweb"), "device": "tpu",
                "source_sha": revision, "source_hashes": campaign.source_hashes(),
                "weightwatcher_sha": ww_commit, "seed": config.seed, "publication_required": False,
                "stages": [stage["stage_id"] for stage in stages], "production_stage_plan": stages,
                "maximum_planned_training_tokens": full["budget_tokens"] +
                     (len(candidates) * stages[0]["budget_tokens"] if profile == "grid" else 0),
                "max_full_budget_multiplier": 1, "max_run_restarts": 2, "poll_seconds": 5,
                "tracking_threads": 2, "drain_timeout": 3600, "min_free_gib": 100,
                "probe_timeout": 1200, "gcs_uri": None, "automatic_allocation": False,
                "optimality_claim": False}
    path = root / "CAMPAIGN.json"
    if path.exists():
        original = tune.read_immutable_json(path)
        # A doc-only change may advance HEAD without changing the training or this plan.
        manifest["source_sha"] = original["source_sha"]
    tune.write_immutable_json(path, manifest)
    tune.write_stage(root / "search" / first, candidates, stages)
    if not (root / "CAMPAIGN_STATUS.json").exists():
        launch.atomic_json(root / "CAMPAIGN_STATUS.json", {"status": "planned", "campaign_id": root.name})
    return tune.read_immutable_json(path)


def handover(profile, work, root):
    def phase(name, **values):
        launch.atomic_json(root / "handover.json", {"phase": name, **values})
        print(name, flush=True)

    try:
        config = TrainingConfig.from_json(CONFIG)
        revision = campaign.source_commit()
        source_checks()
        check_versions("tpu", False)
        pin = re.search(r"^weightwatcher @ git\+.+@([0-9a-f]{40})$",
                        (HERE / "requirements-cpu.txt").read_text(), re.M)
        origin = json.loads(metadata.distribution("weightwatcher").read_text("direct_url.json"))
        ww_commit = origin["vcs_info"]["commit_id"]
        if not pin or ww_commit != pin.group(1):
            raise RuntimeError(f"WeightWatcher differs from the pinned TPU PR: {ww_commit}")
        manifest = make_plan(profile, root, work, config, revision, ww_commit)
        phase("Pausing the old sweep and draining its active run")
        stop_sweep(work, root.name)
        seed_cache(work, config)
        phase("Starting the SGDM experiment")
        result = campaign.start_campaign(manifest, resume=True)
        launch.atomic_json(work / "LATEST_CAMPAIGN.json",
                           {"campaign_id": root.name, "campaign_dir": str(root), "mode": "production"})
        phase("Supervisor launched", pid=result["supervisor_pid"])
    except Exception as exc:
        phase("Failed", error=f"{type(exc).__name__}: {exc}")
        raise


def status(root):
    state = launch.read_json(root / "CAMPAIGN_STATUS.json", {})
    handover_status = launch.read_json(root / "handover.json", {"phase": "Waiting for handover"})
    key = state.get("active_run")
    if not key and state.get("last_completed_run"):
        key = root / "runs" / state["last_completed_run"]
    run = Path(key) if key else None
    row = launch.read_json(run / "TRAINING_STATUS.json", {}) if run else {}
    proof = launch.read_json(run / "PREFLIGHT.json", {}) if run else {}
    return {**handover_status, "campaign": state.get("status"), "error": state.get("error") or handover_status.get("error"),
            "campaign_live": campaign.campaign_supervisor_alive(root),
            "run_live": bool(run and campaign.run_supervisor_alive(run)),
            "addressable_tpu_chips": proof.get("tpu", {}).get("addressable_devices"),
            "candidate": state.get("active_candidate"), "step": row.get("step"),
            "tokens_seen": row.get("tokens_seen"), "training": row.get("status"),
            "validation_perplexity": (row.get("validation") or {}).get("val_perplexity"),
            "output": str(run or root)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("single", "grid"))
    parser.add_argument("action", choices=("start", "status", "_handover"))
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    root = work / "campaigns" / f"sgdm-december-{args.profile}-v1"
    if args.action == "status":
        print(json.dumps(status(root), indent=2))
        return
    if args.action == "_handover":
        handover(args.profile, work, root)
        return
    if not work.is_relative_to(MOUNT) or not os.path.ismount(MOUNT):
        raise SystemExit(f"Mount the persistent disk at {MOUNT} before starting.")
    proof = check_output(root, device="tpu", min_free_gib=100)
    if proof["mount"]["target"] != str(MOUNT):
        raise SystemExit(f"Output resolves to a different mount: {proof['mount']}")
    with (work / "campaign-start.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps(status(root), indent=2))
            print("A launch is already in progress on this TPU.")
            return
        name, owner = live_campaign(work)
        state = launch.read_json(root / "CAMPAIGN_STATUS.json", {})
        if (name == root.name and owner == "campaign") or state.get("workflow_complete"):
            print(json.dumps(status(root), indent=2))
            return
        if name and name not in (OLD_CAMPAIGN, root.name):
            raise SystemExit(f"Different campaign active on this TPU: {name}")
        root.mkdir(parents=True, exist_ok=True)
        with (root / "handover.log").open("a") as log:
            child = subprocess.Popen([sys.executable, "-u", __file__, args.profile, "_handover", str(work)],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, pass_fds=(lock.fileno(),))
    print(f"Detached handover PID {child.pid}. Log: {root}/handover.log", flush=True)
    last = None
    while True:
        snapshot = status(root)
        message = (snapshot["phase"], snapshot["campaign"], snapshot["candidate"])
        if last != message:
            print(" | ".join(str(s) for s in message if s), flush=True)
            last = message
        exit_code = child.poll()
        if exit_code is not None and (exit_code != 0 or not snapshot["campaign_live"]):
            print(json.dumps(snapshot, indent=2))
            complete = launch.read_json(root / "CAMPAIGN_STATUS.json", {}).get("workflow_complete")
            raise SystemExit(exit_code or int(not complete))
        if snapshot["campaign_live"] and snapshot["run_live"] and snapshot["training"] == "training" and (snapshot["step"] or 0) > 0:
            print(json.dumps(snapshot, indent=2))
            return
        time.sleep(3)


if __name__ == "__main__":
    main()
