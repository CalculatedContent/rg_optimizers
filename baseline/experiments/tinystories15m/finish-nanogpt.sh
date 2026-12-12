#!/usr/bin/env bash
set -euo pipefail
report() {
  MPLBACKEND=Agg "$1" - "$2" "$3" <<'PY'
import csv, json, math, sys
from pathlib import Path
from matplotlib import pyplot as plt
root, out = map(Path, sys.argv[1:])
out.mkdir(exist_ok=True)
any_plot = False
for run in sorted((root / "runs").glob("*/*")):
    paths = sorted((run / "tracking/measurements").glob("*.json"))
    if not paths:
        continue
    dest = out / run.parent.name / run.name
    dest.mkdir(parents=True, exist_ok=True)
    train = {}
    log = run / "metrics.jsonl"
    if log.exists():
        for line in log.open():
            r = json.loads(line)
            if r.get("kind") == "train":
                loss = r.get("train_nll")
                if loss is not None and math.isfinite(loss) and loss < 709:
                    train[r["step"]] = math.exp(loss)
    series = []
    for path in paths:
        r = json.loads(path.read_text())
        val = r["validation"]
        assert (val["step"], val["tokens_seen"]) == (r["step"], r["tokens_seen"])
        assert len({l["matrix_name"] for l in r["layers"]}) == len(r["layers"])
        weighted, weights = [], []
        for layer in r["layers"]:
            if layer["clipped_fit_status"] != "success":
                continue
            k, m = layer["n_tail_clip_xmax"], min(layer["shape"])
            a = layer["alpha_clip_xmax"]
            if 0 < k <= m and math.isfinite(a):
                weights.append(k / m)
                weighted.append(a * k / m)
        alpha = math.fsum(weighted)/math.fsum(weights) if weights else None
        series.append((r["step"],r["tokens_seen"],val.get("val_perplexity"),train.get(r["step"]),
                       len(weights),len(r["layers"]),alpha))
    with (dest / "checkpoints.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("step","tokens_seen","val_ppl","train_minibatch_ppl","valid_fits","total_matrices","fixed_alpha_k_over_M"))
        writer.writerows(series)
    if run.parent.name != "full":
        continue
    pts = [p for p in series if p[-1] is not None and p[2] is not None and p[2]>0]
    if not pts:
        continue
    fig, axes = plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    ax, flow = axes
    ax.plot([p[-1] for p in pts],[p[2] for p in pts],".-",label="Validation")
    tr = [p for p in pts if p[3] is not None and p[3]>0]
    if tr: ax.scatter([p[-1] for p in tr],[p[3] for p in tr],s=12,label="Training minibatch")
    ax.set(xlabel="Clipped mean alpha (k/M)",ylabel="Perplexity (log scale)",yscale="log")
    ax.legend()
    flow.plot([p[0] for p in pts],[p[-1] for p in pts],".-")
    flow.axhline(2,color="0.6",linestyle=":")
    flow.set(xlabel="Optimizer step",ylabel="Clipped mean alpha (k/M)")
    fig.suptitle(run.name)
    fig.savefig(dest/"alpha-perplexity.png",dpi=170)
    plt.close(fig)
    any_plot = True
    print(run.name, "latest measured step, tokens, validation PPL, alpha:", *pts[-1][:3], pts[-1][-1],flush=True)
if not any_plot:
    raise SystemExit("No full-run checkpoint with paired validation PPL and valid clipped fits; TPU release cancelled.")
PY
}
SELF=$(realpath "$0")
mode=${1:-export-and-stop}
if [[ "$mode" == tinystories ]]; then
  dst=${2:-"$HOME/tinystories15m"}
  mkdir -p "$dst"
  cd "$dst"
  fetch() {
    local file=$1 hash=$2 url=$3
    if ! echo "$hash  $file" | sha256sum --check --status 2>/dev/null; then
      curl --fail --location --retry 3 --continue-at - "$url" -o "$file.part"
      echo "$hash  $file.part" | sha256sum --check
      mv "$file.part" "$file"
    fi
    echo "Verified $PWD/$file"
  }
  fetch stories15M.pt 3da00c0fef684f3f83b457736837c46ab55e92a26662b61d6104de2d271c708d https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.pt
  fetch TinyStories_all_data.tar.gz 26cf7605aca15bc4ea6fa637256400d9d01317b28ed296172b2d1dd160cd7699 https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStories_all_data.tar.gz
  exit
fi
if [[ "$mode" == worker ]]; then
  disk=$2
  dir=$3
  cd "$dir"
  mkdir analysis
  mount=/mnt/disks/rg-data
  mountpoint -q "$mount"
  dev="/dev/disk/by-id/google-$disk"
  [[ -b "$dev" ]] || dev=/dev/disk/by-id/google-persistent-disk-1
  [[ -b "$dev" ]]
  src=$(findmnt -nro SOURCE --mountpoint "$mount")
  chain=$(lsblk -snrpo NAME "$src")
  grep -Fx "$(readlink -f "$dev")" <<<"$chain" >/dev/null
  work="$mount/gpt2small/stock_gpt2_sgdm_december_20261204"
  root="$work/campaigns/sgdm-december-grid-v2"
  py="$work/venv-tpu-xla26/bin/python"
  cd "$work/rg_optimizers/baseline/experiments/stock_gpt2_sgdm_december_20261204"
  "$py" -u - "$root" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,str(Path("scripts").resolve()))
from restart_sgdm import drain_campaign
root=Path(sys.argv[1])
assert (root/"runs").is_dir()
print("Pausing campaign and draining pending diagnostics...",flush=True)
drain_campaign(root)
PY
  report "$py" "$root" "$dir/analysis"
  cd "$work"
  # Original filenames and directory layout for every stage and campaign in this run tree.
  find campaigns -type f \( -iname '*.csv' -o -iname '*.json' -o -iname '*.jsonl' -o -iname '*.log' -o -iname '*.txt' -o -iname '*.png' -o -iname '*.pdf' -o -name TRAINING_DONE \) -print0 > "$dir/files"
  tar czf "$dir/nanogpt-results.tgz" --null -T "$dir/files" -C "$dir" analysis
  cd "$dir"
  sha256sum nanogpt-results.tgz > SHA256SUMS
  sync -f "$mount"
  exit
fi
[[ "$mode" == export-and-stop ]] || exit 2
node=nanogpt-sgdm-dec-8
project=tpu-builders-504820
zone=us-west4-a
identity=(--account=charles@calculatedcontent.com --project="$project")
flags=("${identity[@]}" --zone="$zone")
stamp="$(date -u +%Y%m%d-%H%M%S)-$RANDOM"
dest="$HOME/nanogpt-export-$stamp"
remote="/tmp/nanogpt-export-$stamp"
mkdir -m 700 "$dest"
cd "$dest"
gcloud compute tpus tpu-vm describe "$node" "${flags[@]}" --format=json > node.json
jq -e '.acceleratorType=="v5litepod-8" and (.dataDisks|length)==1' node.json >/dev/null
disk=$(jq -er '.dataDisks[0].sourceDisk|split("/")|last' node.json)
[[ "$disk" =~ ^[a-z0-9-]+$ ]]
queue=$(jq -r '.queuedResource // empty' node.json)
if [[ -n "$queue" ]]; then
  gcloud alpha compute tpus queued-resources describe "${queue##*/}" "${flags[@]}" --format=json > queue.json
  jq -e --arg n "$node" '(.tpu.nodeSpec|length)==1 and .tpu.nodeSpec[0].nodeId==$n and (.tpu.nodeSpec[0].multiNodeParams==null)' queue.json >/dev/null
fi
tpu=(gcloud compute tpus tpu-vm)
"${tpu[@]}" ssh "$node" "${flags[@]}" --worker=0 --command="mkdir -m 700 '$remote'"
"${tpu[@]}" scp "$SELF" "$node:$remote/finish.sh" "${flags[@]}" --worker=0
"${tpu[@]}" ssh "$node" "${flags[@]}" --worker=0 --command="bash '$remote/finish.sh' worker '$disk' '$remote'"
for file in SHA256SUMS nanogpt-results.tgz; do
  "${tpu[@]}" scp "$node:$remote/$file" . "${flags[@]}" --worker=0
done
sha256sum -c SHA256SUMS
tar xzf nanogpt-results.tgz analysis
find "$dest/analysis/full" -name '*.png' -print
snap="nanogpt-data-$stamp"
gcloud compute snapshots create "$snap" "${identity[@]}" --source-disk="$disk" --source-disk-zone="$zone"
gcloud compute snapshots describe "$snap" "${identity[@]}" --format=json > snapshot.json
jq -e --arg disk "$disk" '.status=="READY" and (.sourceDisk|split("/")|last)==$disk' snapshot.json >/dev/null
echo "Verified full data-disk snapshot: $snap. Local measurements and plots: $dest"
if [[ -n "$queue" ]]; then
  gcloud alpha compute tpus queued-resources delete "${queue##*/}" "${flags[@]}" --force --quiet
else
  "${tpu[@]}" stop "$node" "${flags[@]}" --quiet
fi
"${tpu[@]}" list "${flags[@]}" --format='table(name.basename(),state)'
