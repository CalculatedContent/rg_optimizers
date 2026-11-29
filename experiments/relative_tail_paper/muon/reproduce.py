"""Rebuild the two historical MNIST Muon figures from the included inputs."""
from pathlib import Path
import subprocess
import sys

from plot_muon30 import plot


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(root / "figure17_muon.py")], check=True)
    plot()
    print("Rebuilt figure17_muon_long and figure18_muon_30 (PDF and PNG).")
