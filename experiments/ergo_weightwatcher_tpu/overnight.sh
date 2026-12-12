#!/usr/bin/env bash
# Run from the TPU VM. Checkpoints are written by analyze.py on the data disk.
set -euo pipefail
cd "$(dirname "$0")"
export DATA_MOUNT=${DATA_MOUNT:-/mnt/disks/rg-data}
base="$DATA_MOUNT/ergo-results/ww-ergo-pr403"
mkdir -p "$HOME/.local/share/ww-ergo-overnight"
exec 9>"$HOME/.local/share/ww-ergo-overnight/trial.lock"
if ! flock -n 9; then
    echo "An overnight trial is already running."
    exit 1
fi

# Retire this user's ERGO workers before setup opens the TPU. Include the
# earlier stdin benchmark and launcher, and downloads started by those jobs.
python3 - "$base" <<'PY'
import os
from pathlib import Path
import select
import signal
import sys
import time

base = Path(sys.argv[1])
experiment = Path.cwd()
launch_dir = Path.home() / ".local/share"
jobs, children = set(), {}
ancestors = set()
pid = os.getpid()
while pid:
    ancestors.add(pid)
    pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
for proc in Path("/proc").glob("[0-9]*"):
    try:
        if proc.stat().st_uid != os.getuid():
            continue
        pid = int(proc.name)
        if pid in ancestors:
            continue
        args = [os.fsdecode(x) for x in (proc / "cmdline").read_bytes().split(b"\0") if x]
        if not args:
            continue
        ppid = int((proc / "stat").read_text().rsplit(")", 1)[1].split()[1])
        children.setdefault(ppid, []).append(pid)
        exe = Path(args[0]).name
        cwd = (proc / "cwd").readlink()
        log = (proc / "fd/1").readlink()
        runner_dir = cwd == experiment or (cwd.parent == launch_dir and cwd.name.startswith("ww-ergo-"))
        if exe.startswith("python") and (
            ((runner_dir or log.is_relative_to(base)) and any(Path(arg).name == "analyze.py" for arg in args[1:]))
            or ("-" in args[1:] and log.is_relative_to(base))
            or (cwd == experiment and log.name == "setup.log")
        ):
            jobs.add(pid)
        if runner_dir and exe in {"bash", "flock"} and any(
            arg == "setup.sh" or ("bash setup.sh" in arg and "analyze.py" in arg) for arg in args[1:]
        ):
            jobs.add(pid)
    except (OSError, IndexError, ValueError):
        continue

todo = list(jobs)
while todo:
    new = set(children.get(todo.pop(), [])) - jobs
    jobs.update(new)
    todo.extend(new)
print("Previous ERGO processes:", sorted(jobs), flush=True)
remaining = {}
events = select.poll()
for pid in jobs:
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        continue
    remaining[fd] = pid
    events.register(fd, select.POLLIN)
for sig in (signal.SIGTERM, signal.SIGKILL):
    for fd in remaining:
        try:
            signal.pidfd_send_signal(fd, sig)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 30
    while remaining and (seconds := deadline - time.monotonic()) > 0:
        for fd, _ in events.poll(int(seconds * 1000) + 1):
            events.unregister(fd)
            del remaining[fd]
            os.close(fd)
if remaining:
    sys.exit(f"ERGO processes still stopping: {sorted(remaining.values())}. Setup has not started.")
PY

echo "Setup started at $(date -u -Iseconds)"
bash setup.sh || { status=$?; echo "Setup failed with status $status."; exit "$status"; }
out="$base/full-moe"
echo "Eight-hour analysis started at $(date -u -Iseconds). Checkpoints: $out"
status=0
timeout --kill-after=60s 8h "$HOME/.local/bin/python3.11" -u analyze.py || status=$?
case "$status" in
    0) echo "Full analysis completed." ;;
    124) echo "Eight-hour trial ended at its time limit." ;;
    *) echo "Analysis exited with status $status at $(date -u -Iseconds)." ;;
esac
exit "$status"
