"""Reproduce both updated figures and the printed model averages from the archived fits."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--paper", type=Path, help="Write the finished image files into a manuscript directory")
    args = cli.parse_args()
    sources = HERE / "mlp"
    images = HERE / "figures"
    images.mkdir(exist_ok=True)
    subprocess.run([sys.executable, str(sources/"reproduce.py")], check=True)
    subprocess.run([sys.executable, str(HERE/"reproduce_shakespeare/reproduce.py"), "--figures", str(images)], check=True)
    subprocess.run([sys.executable, str(HERE/"numbers/audit_v9_numbers.py"), "--mlp-data", str(sources/"data"),
                    "--muon-rows", str(HERE/"muon/inputs/published_mnist_muon_rows.csv"), "--output", str(HERE/"numbers")], check=True)
    if args.paper:
        project = args.paper.resolve()
        if not (project/"optimizer_experiments.tex").is_file():
            cli.error("--paper must contain optimizer_experiments.tex")
        target = project/"optimizer_images"
        target.mkdir(exist_ok=True)
        shutil.copy2(sources/"figures/optimizer_figures.pdf", project/"optimizer_figures.pdf")
        shutil.copy2(sources/"figures/figure15_accuracy.png", target/"figure15_accuracy.png")
        for basename in ("shakespeare_sgdm.pdf","shakespeare_modified.pdf"):
            shutil.copy2(images/basename,target/basename)


if __name__ == "__main__":
    main()
