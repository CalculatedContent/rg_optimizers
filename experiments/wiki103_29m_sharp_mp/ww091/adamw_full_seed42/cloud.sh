#!/usr/bin/env bash
set -Eeuo pipefail
# Remote SSH fragments expand on the VM.
# shellcheck disable=SC2016
# Cloud Shell client. Only create-cpu, resume-cpu and resume-tpu start billable resources.
if [[ ${1:-} != worker ]]; then
  action=${1:-check}
  case "$action" in
    check|start|status|get|create-cpu|resume-cpu|stop-cpu|delete-cpu|resume-tpu) ;;
    *) echo "Usage: bash $0 check|start|status|get|create-cpu|resume-cpu|stop-cpu|delete-cpu|resume-tpu" >&2; exit 2 ;;
  esac
  project=tpu-builders-504820
  zone=us-west4-a
  disk=wiki103-seed42-data
  cpu=ww29m-seed42-replay
  archive=ww29m-results.tar.gz
  flags=(--project="$project" --zone="$zone")
  fail_client() { echo "$*" >&2; exit 1; }
  pd=$(gcloud compute disks describe "$disk" "${flags[@]}" --format=json)
  jq -e --arg d "$disk" '.name==$d and .status=="READY"' <<<"$pd" >/dev/null || fail_client "Expected READY disk $disk."
  if [[ $action == check ]]; then
    echo "$project  $zone"
    jq '{name,status,sizeGb,users}' <<<"$pd"
  fi
  if jq -e --arg vm "/instances/$cpu" 'any(.users[]?;endswith($vm))' <<<"$pd" >/dev/null; then
    host=$cpu
    kind=cpu
    remote=(gcloud compute)
    vm=$(gcloud compute instances describe "$cpu" "${flags[@]}" --format=json)
    jq -e --arg d "$disk" --arg vm "$cpu" '
      .name==$vm and .labels.ww29m=="seed42-replay" and (.disks|length)==2 and
      any(.disks[]; .boot==true) and
      any(.disks[]; .boot!=true and .deviceName==$d and .mode=="READ_ONLY" and
          .autoDelete==false and (.source|endswith("/disks/"+$d)))' <<<"$vm" >/dev/null ||
        fail_client "Unrecognized VM or unsafe data disk configuration. No changes made."
    state=$(jq -r '.status' <<<"$vm")
    echo "CPU VM $host  $state"
    case "$action" in
      check) exit 0 ;;
      create-cpu|resume-tpu) fail_client "CPU VM already exists." ;;
      resume-cpu) gcloud compute instances start "$cpu" "${flags[@]}"; exit 0 ;;
      stop-cpu) gcloud compute instances stop "$cpu" "${flags[@]}"; exit 0 ;;
      delete-cpu)
        echo "This deletes the analysis VM and all results on its boot disk. The training disk stays intact."
        gcloud compute instances delete "$cpu" --keep-disks=data "${flags[@]}"; exit 0 ;;
    esac
    [[ $state == RUNNING ]] || fail_client "If stopped, run resume-cpu first. Then use status, get, or start to resume work."
  else
    case "$action" in stop-cpu|delete-cpu|resume-cpu) fail_client "No managed CPU VM attached to $disk." ;; esac
    nodes=$(gcloud compute tpus tpu-vm list "${flags[@]}" --format=json)
    attached=$(jq -c --arg d "/disks/$disk" '[.[] | select(any(.dataDisks[]?; .sourceDisk|endswith($d)))]' <<<"$nodes")
    if [[ $action == check ]]; then
      jq -r '.[] | [(.name|split("/")|last),.state,(.dataDisks[]?.sourceDisk // "-")] | @tsv' <<<"$nodes"
    fi
    if [[ $attached == '[]' ]] && jq -e '(.users|length)==0' <<<"$pd" >/dev/null; then
      if [[ $action == create-cpu ]]; then
        echo "Creating a billable 8-vCPU VM. It stops after 24 hours. Boot disk charges continue until deletion."
        gcloud compute instances create "$cpu" "${flags[@]}" --machine-type=e2-standard-8 \
          --image-project=debian-cloud --image-family=debian-12 --boot-disk-size=40GB \
          --disk="name=$disk,device-name=$disk,mode=ro,auto-delete=no" \
          --max-run-duration=24h --instance-termination-action=STOP \
          --labels=ww29m=seed42-replay --no-service-account --no-scopes
        exit 0
      fi
      echo "Disk is unattached. Use create-cpu for a billable analysis VM, then start."
      [[ $action == check ]] && exit 0
      exit 1
    fi
    [[ $action != create-cpu ]] || fail_client "Disk already attached. No new resources created."
    if [[ $action == resume-tpu ]]; then
      stopped=$(jq -er '[.[] | select(.state=="STOPPED") | .name | split("/") | last] | select(length==1) | .[0]' <<<"$attached") ||
        fail_client "No unique stopped TPU attached to the training disk."
      echo "Starting the existing billable TPU $stopped."
      gcloud compute tpus tpu-vm start "$stopped" "${flags[@]}"
      exit 0
    fi
    if jq -e 'length==1 and .[0].state=="STOPPED"' <<<"$attached" >/dev/null; then
      echo 'TPU is STOPPED. Use resume-tpu to start that billable TPU, then use start.'
      [[ $action == check ]] && exit 0
      exit 1
    fi
    host=$(jq -er --arg h "${WW29M_TPU:-}" '
      [.[] | select(.state=="READY") | .name | split("/") | last | select($h=="" or .==$h)]
      | select(length==1) | .[0]' <<<"$attached") ||
        fail_client "Need one READY TPU with $disk. If several match, export WW29M_TPU=the-matching-name."
    echo "TPU VM $host  READY  worker 0"
    [[ $action != check ]] || exit 0
    kind=tpu
    remote=(gcloud compute tpus tpu-vm)
    flags+=(--worker=0)
  fi
  ww_remote() { "${remote[@]}" ssh "$host" "${flags[@]}" --quiet --command="$1"; }
  ww_copy() { "${remote[@]}" scp "$1" "$2" "${flags[@]}" --quiet; }
  here=$(cd "$(dirname "$0")" && pwd)
  rev=$(git -C "$here" rev-parse HEAD)
  [[ "$rev" =~ ^[a-f0-9]{40}$ ]] || fail_client "Checkout has no commit."
  folder=experiments/wiki103_29m_sharp_mp/ww091/adamw_full_seed42
  # The host fetches the same commit from GitHub, including on a fresh CPU VM.
  checkout="rg-ww29m-$rev"
  job="$checkout/$folder/.work"
  case "$action" in
    start)
      if [[ $kind == cpu ]]; then
        for n in {1..12}; do
          if ww_remote true; then break; fi
          (( n < 12 )) || fail_client "SSH unavailable. Retry start after the VM finishes booting."
          sleep 5
        done
      fi
      ww_remote "set -eu
        export WW29M_HOST_KIND=$kind
        rev=$rev
        folder=$folder
        repo=$checkout
"'      cd "$HOME"
        if ! command -v git >/dev/null && [ "$WW29M_HOST_KIND" = cpu ]; then
            sudo apt-get -o DPkg::Lock::Timeout=240 -o Acquire::Retries=3 update -qq
            sudo apt-get -o DPkg::Lock::Timeout=240 -o Acquire::Retries=3 install -y -qq git ca-certificates
        fi
        if [ ! -e "$repo" ]; then
            tmp=$(mktemp -d "$HOME/.ww29m.XXXXXXXX")
            (
              cd "$tmp"
              git init -q
              git remote add origin https://github.com/CalculatedContent/rg_optimizers.git
              git fetch -q --filter=blob:none --depth=1 origin "$rev"
              git sparse-checkout init --no-cone
              git sparse-checkout set --no-cone "/$folder/"
              git checkout -q --detach FETCH_HEAD
            )
            mv -T "$tmp" "$repo"
        fi
        cd "$repo/$folder"
        test "$(git rev-parse HEAD)" = "$rev"
        git diff --quiet HEAD -- .
        mkdir -p .work
        nohup bash ww29m.sh worker >>.work/run.log 2>&1 </dev/null &
        echo "Launched PID $! on the disk host. Use status to follow progress."'
      ;;
    status)
      ww_remote "cd $job && { tail -n 16 run.log; cat STATE; }"
      ;;
    get)
      ww_remote "cd $job && grep -qx COMPLETE STATE" ||
        fail_client "Results incomplete. Check status first."
      mkdir -p "$here/results"
      stage=$(mktemp -d "$here/results/.incoming.XXXXXXXX")
      trap 'rm -rf -- "$stage"' EXIT
      for name in "$archive.sha256" "$archive"; do
          ww_copy "$host:$job/$name" "$stage/$name"
      done
      digest=$(awk 'NR==1 {print $1}' "$stage/$archive.sha256")
      [[ $digest =~ ^[a-fA-F0-9]{64}$ ]] || fail_client "Missing SHA-256 digest."
      (
        cd "$stage"
        printf '%s  %s\n' "$digest" "$archive" | sha256sum --check -
        # Only the generated, one-level results tree may enter the checkout.
        python3 - "$archive" <<'PY'
import pathlib, re, sys, tarfile
with tarfile.open(sys.argv[1]) as tf:
    roots = set()
    for m in tf:
        p = pathlib.PurePosixPath(m.name)
        if (not p.parts or not re.fullmatch(r"step-[0-9]+(?:-[0-9]{8}T[0-9]{6}Z)?", p.parts[0])
                or not ((len(p.parts) == 1 and m.isdir()) or
                        (len(p.parts) == 2 and m.isfile() and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", p.name)))):
            raise RuntimeError(f"Unexpected result path {m.name}")
        roots.add(p.parts[0])
    if len(roots) != 1:
        raise RuntimeError("Expected one step folder")
    tf.extractall()
PY
        cd step-*
        sha256sum --check --quiet SHA256SUMS
      )
      for src in "$stage"/step-*; do
          dest="$here/results/${src##*/}"
          if [[ -e "$dest" ]]; then
              diff -qr "$dest" "$src" || fail_client "Existing folder differs. Preserving both the checkout and original VM results."
          else
              mv -T "$src" "$dest"
          fi
          echo "Verified results in $dest"
          cat "$dest/coverage.json"
      done
      ;;
  esac
  exit 0
fi
