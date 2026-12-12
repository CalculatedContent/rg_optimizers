"""Exercise disk discovery and hot attachment without cloud credentials or root."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("setup.sh")
DISK = "projects/tpu-builders-504820/zones/us-west4-a/disks/ww-ergo-1day-work"

# Simulate the boot-only VM and the device appearing after attach. Stop at the
# installer boundary so these mount tests never modify the host's Python.
STUBS = r"""
function hostname { echo 10.0.0.2; }
function gcloud {
    echo "$*" >> "$fixture/cloud-log"
    case "$4" in
        tpu-vm)
            if [[ $5 == describe ]]; then cat "$fixture/node"; return; fi
            [[ $5 == attach-disk && $6 == ww-ergo-followup-72h ]] || return 2
            [[ " $* " == *" --disk=ww-ergo-1day-work "* && " $* " == *" --mode=read-write "* ]] || return 2
            [[ ! -e "$fixture/denied" ]] || return 1
            cp "$fixture/attached" "$fixture/node" ;;
        *) return 2 ;;
    esac
}
function mountpoint { [[ -e "$fixture/mounted" ]]; }
function findmnt { if [[ "$*" == *'SOURCE /' ]]; then echo /dev/sda1; else echo '8:16'; fi; }
function lsblk {
    case "$*" in
        '-snrpo NAME,TYPE /dev/sda1') printf '/dev/sda1 part\n/dev/sda disk\n' ;;
        '-dnrpo NAME,TYPE')
            echo '/dev/sda disk'
            if [[ -e "$fixture/settled" ]]; then
                echo '/dev/sdb disk'
                if [[ -e "$fixture/extra-disk" ]]; then echo '/dev/sdc disk'; fi
            fi ;;
        '-dn /dev/sdb') return 0 ;;
        '-dnro MAJ:MIN /dev/sdb') echo '8:16' ;;
        *) return 1 ;;
    esac
}
function sleep { touch "$fixture/settled"; }
function sudo {
    case "$1" in
        blkid) [[ "${*: -1}" == /dev/sdb ]] && echo ext4 ;;
        mkdir) command "$@" ;;
        mount) [[ $2 == /dev/sdb && $3 == "$DATA_MOUNT" ]] || return 1
               echo "$2" >> "$fixture/mount-log"
               touch "$fixture/mounted"
               mkdir -p "$DATA_MOUNT/ergo-results" ;;
        *) return 2 ;;
    esac
}
function uv { echo "reached installer"; return 77; }
"""


class SetupDiskTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.node = {"networkEndpoints": [{"ipAddress": "10.0.0.2"}]}
        self.attached = dict(self.node, dataDisks=[{"sourceDisk": DISK, "mode": "READ_WRITE"}])
        (self.root / "node").write_text(json.dumps(self.node))
        (self.root / "attached").write_text(json.dumps(self.attached))
        (self.root / "env.sh").write_text(STUBS)

    def run_setup(self):
        env = dict(os.environ, fixture=str(self.root), BASH_ENV=str(self.root / "env.sh"),
                   DATA_MOUNT=str(self.root / "mount"), DATA_DEVICE="", RG_DATA_DISK="ww-ergo-1day-work",
                   TPU_NAME="ww-ergo-followup-72h", TPU_PROJECT="tpu-builders-504820", TPU_ZONE="us-west4-a")
        return subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)

    def test_boot_only_then_rerun(self):
        for _ in range(2):
            result = self.run_setup()
            self.assertEqual(result.returncode, 77, result.stderr)
        self.assertEqual((self.root / "cloud-log").read_text().count("attach-disk"), 1)
        self.assertEqual((self.root / "mount-log").read_text().splitlines(), ["/dev/sdb"])

    def test_already_attached(self):
        (self.root / "node").write_text(json.dumps(self.attached))
        self.assertEqual(self.run_setup().returncode, 77)
        self.assertNotIn("attach-disk", (self.root / "cloud-log").read_text())

    def test_attach_denied(self):
        (self.root / "denied").touch()
        self.assertNotEqual(self.run_setup().returncode, 0)
        self.assertFalse((self.root / "mounted").exists())

    def test_ambiguous_guest_devices(self):
        (self.root / "extra-disk").touch()
        result = self.run_setup()
        self.assertIn("could not identify", result.stderr)
        self.assertFalse((self.root / "mounted").exists())

    def test_wrong_node(self):
        (self.root / "node").write_text(json.dumps({"networkEndpoints": [{"ipAddress": "10.0.0.3"}]}))
        self.assertIn("does not match this VM", self.run_setup().stderr)
        self.assertNotIn("attach-disk", (self.root / "cloud-log").read_text())


if __name__ == "__main__":
    unittest.main()
