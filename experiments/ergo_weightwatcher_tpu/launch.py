"""Start the single ERGO TPU and launch its setup and calculations from Cloud Shell."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time

PROJECT = "tpu-builders-504820"
ZONE = "us-west4-a"
NODE = "ww-ergo-followup-72h"
PILOT = "ww-ergo-queued-1day"
# Pin the VM scripts that were tested together in rg_optimizers PR 188.
CODE = "b88b43534707b9b9dd1049cd411f094491f35622"
RAW = f"https://raw.githubusercontent.com/CalculatedContent/rg_optimizers/{CODE}/experiments/ergo_weightwatcher_tpu"
SNAPSHOT = Path.home() / f"{PILOT}.json"
SCOPE = [f"--project={PROJECT}", f"--zone={ZONE}"]


def gcloud(group, *args):
    return ["gcloud", "alpha", "compute", "tpus", group, *args, *SCOPE]


def records(group):
    return json.loads(subprocess.check_output(gcloud(group, "list", "--format=json")))


def basename(resource):
    return resource.rsplit("/", 1)[-1]


def source_disk(spec):
    """Use the pilot's attached disk even when its GCE name differs from its mount point."""
    attached = [basename(entry["source"]) for entry in spec.get("dataDisks", [])
                if entry.get("mode") != "READ_ONLY"]
    selected = os.environ.get("RG_DATA_DISK")
    if selected:
        if attached and selected not in attached:
            raise SystemExit(f"{selected} is not among the writable attached disks: {attached}")
        return selected
    if len(attached) == 1:
        return attached[0]
    if not attached or "rg-data" in attached:
        return "rg-data"
    raise SystemExit(f"Select the results disk with RG_DATA_DISK from {attached}")


def pilot_settings(queues):
    if SNAPSHOT.is_file() and SNAPSHOT.stat().st_size:
        saved = json.loads(SNAPSHOT.read_text())
        if saved.get("dataDisks"):
            return saved
    for queue in queues:
        for spec in queue.get("tpu", {}).get("nodeSpec", []):
            if spec.get("nodeId") == PILOT:
                return spec.get("node", {})
    return {}


def prepare(queues):
    for queue in queues:
        if basename(queue["name"]) == NODE:
            specs = queue["tpu"]["nodeSpec"]
            if len(specs) != 1 or specs[0].get("nodeId") != NODE:
                raise SystemExit(f"Existing queue {NODE} targets a different node.")
            print(f"Using existing TPU request {NODE}", flush=True)
            return

    nodes = records("tpu-vm")
    old = next((node for node in nodes if basename(node["name"]) == PILOT), None)
    config = old or pilot_settings(queues)
    disk = source_disk(config)
    # Check the disk in this zone before releasing the pilot or queuing a replacement.
    disk_json = subprocess.check_output(["gcloud", "compute", "disks", "describe", disk,
                                         *SCOPE, "--format=json"])
    source = json.loads(disk_json)["selfLink"].split("/projects/", 1)[1]
    if old:
        if disk not in [basename(d["source"]) for d in old.get("dataDisks", [])]:
            raise SystemExit(f"Could not verify that {disk} is attached to {PILOT}.")
        with tempfile.NamedTemporaryFile("w", dir=SNAPSHOT.parent, delete=False) as f:
            json.dump(old, f)
        Path(f.name).replace(SNAPSHOT)
        print(f"Releasing {PILOT}; settings saved to {SNAPSHOT}", flush=True)
        subprocess.run(gcloud("tpu-vm", "delete", PILOT), check=True)

    accelerator = config.get("acceleratorType") or "v5litepod-1"
    runtime = config.get("runtimeVersion") or "v2-alpha-tpuv5-lite"
    print(f"Requesting {NODE}: {accelerator}, {runtime}, disk {disk}, 72 hours", flush=True)
    subprocess.run(gcloud("queued-resources", "create", NODE, f"--node-id={NODE}",
                          f"--accelerator-type={accelerator}", f"--runtime-version={runtime}",
                          f"--data-disk=source=projects/{source},mode=read-write",
                          "--provisioning-model=flex-start", "--max-run-duration=72h"),
                   check=True)


# Keep the launch lock across setup and analysis to protect a running TPU job.
REMOTE = r"""
set -euo pipefail
work="$HOME/.local/share/ww-ergo-CODE_REV"
mkdir -p "$work"
cd "$work"
out=/mnt/disks/rg-data/ergo-results/ww-ergo-pr403
if ! flock -n "$work/launch.lock" true || { [[ -f "$out/run.lock" ]] && ! flock -n "$out/run.lock" true; }; then
    echo "ERGO worker already running. Log: $out/run.log"
    exit 0
fi
for file in setup.sh analyze.py; do
    tmp=$(mktemp "$work/$file.XXXXXX")
    curl -fsSL --retry 4 "GITHUB_RAW/$file" -o "$tmp"
    mv "$tmp" "$file"
done

if ! mountpoint -q /mnt/disks/rg-data; then
    export DATA_DEVICE=/dev/disk/by-id/google-DISK_NAME
    if [[ ! -b "$DATA_DEVICE" && SINGLE_DISK == yes ]]; then
        # TPU guests may use a generic guest device name. Exclude the root disk.
        root_disk=$(lsblk -snrpo NAME,TYPE "$(findmnt -enro SOURCE /)" | awk '$2=="disk"{print $1}')
        [[ -n "$root_disk" ]]
        mapfile -t others < <(lsblk -dnrpo NAME,TYPE | awk -v boot="$root_disk" '$2=="disk" && $1!=boot {print $1}')
        if (( ${#others[@]} == 1 )); then export DATA_DEVICE="${others[0]}"; fi
    fi
fi
ticket=$(mktemp -d "$work/start.XXXXXX")
export ticket
nohup flock -n "$work/launch.lock" bash -ec '
    bash setup.sh
    out=/mnt/disks/rg-data/ergo-results/ww-ergo-pr403
    touch "$ticket/setup-ok"
    exec "$HOME/.local/bin/python3.11" -u analyze.py >>"$out/run.log" 2>&1
' >>"$work/setup.log" 2>&1 </dev/null &
job=$!
echo "Starting setup on $(hostname). PID $job"
echo "Setup: $work/setup.log"
echo "Calculations: $out/run.log"
while [[ ! -f "$ticket/setup-ok" ]]; do
    if ! kill -0 "$job" 2>/dev/null; then
        tail -n 30 "$work/setup.log"
        wait "$job"
        exit 1
    fi
    sleep 2
done
rm "$ticket/setup-ok"
rmdir "$ticket"
echo "TPU SVD check passed. Launched WeightWatcher. Log: $out/run.log"
"""


def main():
    prepare(records("queued-resources"))
    previous = None
    while True:
        raw = subprocess.check_output(gcloud("queued-resources", "describe", NODE, "--format=json"))
        queue = json.loads(raw)
        state = queue.get("state", {}).get("state")
        if state != previous:
            print(f"{NODE}: {state}", flush=True)
            previous = state
        if state == "ACTIVE":
            break
        if state in {"FAILED", "SUSPENDING", "SUSPENDED", "DELETING"}:
            raise SystemExit(f"TPU request ended before launch: {queue.get('state')}")
        time.sleep(30)

    node = json.loads(subprocess.check_output(gcloud("tpu-vm", "describe", NODE, "--format=json")))
    disks = node.get("dataDisks", [])
    disk = source_disk(node)
    if disk not in [basename(d["source"]) for d in disks]:
        raise SystemExit(f"Data disk {disk} is not attached to {NODE}.")
    remote = (REMOTE.replace("CODE_REV", CODE[:12]).replace("GITHUB_RAW", RAW)
              .replace("DISK_NAME", shlex.quote(disk)).replace("SINGLE_DISK", "yes" if len(disks) == 1 else "no"))
    ssh = ["gcloud", "compute", "tpus", "tpu-vm", "ssh", NODE, *SCOPE, "--worker=0",
           "--command", "bash -c " + shlex.quote(remote)]
    for attempt in range(3):
        result = subprocess.run(ssh)
        if result.returncode == 0:
            return
        if result.returncode != 255 or attempt == 2:
            raise SystemExit(result.returncode)
        time.sleep(15)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
