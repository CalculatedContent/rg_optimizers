#!/usr/bin/env bash
# Called only from the optional Google Cloud launcher.
set -Eeuo pipefail
disk=/mnt/disks/rg-data
dev=/dev/disk/by-id/google-wiki103-seed42-data
if ! mountpoint -q "$disk"; then
    if [[ ! -b "$dev" && "$WW29M_HOST_KIND" == tpu ]]; then dev=/dev/disk/by-label/wiki103seed42; fi
    [[ -b "$dev" ]] || { echo 'Expected disk device missing. No mount attempted.'; lsblk -f; exit 1; }
    [[ $(sudo blkid -s TYPE -o value "$dev") == ext4 ]] || { echo "Expected ext4 data disk."; exit 1; }
    if findmnt -rn -S "$(readlink -f "$dev")" >/dev/null; then
        disk=$(findmnt -rn -S "$(readlink -f "$dev")" -o TARGET | head -1)
    else
        sudo mkdir -p "$disk"
        sudo mount -t ext4 -o ro,noload,nosuid,nodev "$dev" "$disk"
    fi
fi
mountpoint -q "$disk"
findmnt -no SOURCE,TARGET,FSTYPE,OPTIONS --mountpoint "$disk"
if [[ -b "$dev" && "$(readlink -f "$(findmnt -nro SOURCE --mountpoint "$disk")")" != "$(readlink -f "$dev")" ]]; then
    echo 'Mounted device does not match the training disk.'; exit 1
fi
printf '%s\n' "$disk" > "$1"
