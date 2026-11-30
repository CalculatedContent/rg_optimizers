"""Rebuild the section plots and seed summaries from the bundled measurements."""
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
OPTION = HERE.parent / "two_pages" / "optimizer_images"
SHORT = HERE.parent / "one_page" / "optimizer_images"


def main():
    for study in ("early", "late"):
        subprocess.run([sys.executable, str(HERE / study / "reproduce.py")], check=True)
    shutil.copy2(HERE / "early" / "sgdm_early_accuracy.pdf", OPTION)
    shutil.copy2(HERE / "late" / "late_test_trajectory.pdf", OPTION)
    subprocess.run([sys.executable, str(HERE / "adam" / "plot_adamw.py"),
                    "--output", str(OPTION / "adamw_comparison.pdf")], check=True)
    subprocess.run([sys.executable, str(HERE / "layers" / "reproduce.py"),
                    "--figures", str(SHORT)], check=True)
    shutil.copy2(SHORT / "shakespeare_modified.pdf", OPTION)


if __name__ == "__main__":
    main()
