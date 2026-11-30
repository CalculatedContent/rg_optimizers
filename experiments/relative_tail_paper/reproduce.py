"""Rebuild the paper's optimizer and Shakespeare figures from the bundled data."""

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def main():
    for study in ("selection", "mlp", "confidence", "muon", "shakespeare", "shakespeare_long_adamw"):
        study_dir = ROOT / study
        print(f"Rebuilding {study}", flush=True)
        subprocess.run([sys.executable, "reproduce.py"], cwd=study_dir, check=True)


if __name__ == "__main__":
    main()
