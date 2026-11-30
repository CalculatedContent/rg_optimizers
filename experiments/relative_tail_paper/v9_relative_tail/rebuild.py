"""Reproduce both updated figures and the printed model averages from the archived fits."""
import argparse
import shutil
import subprocess
import sys

import pymupdf
from pathlib import Path

HERE = Path(__file__).resolve().parent


def assemble_shakespeare_figure(images):
    """The supplemental two-column plate uses the same panels as the paper."""
    with pymupdf.open(images/"shakespeare_sgdm.pdf") as sgdm, \
         pymupdf.open(images/"shakespeare_modified.pdf") as corrected, \
         pymupdf.open() as pair:
        bounds = sgdm[0].rect
        assert bounds == corrected[0].rect
        gutter = 12
        page = pair.new_page(width=2*bounds.width + gutter, height=bounds.height)
        page.show_pdf_page(bounds, sgdm)
        page.show_pdf_page(bounds + (bounds.width + gutter, 0, bounds.width + gutter, 0), corrected)
        pair.save(images/"figure19_shakespeare.pdf", garbage=4, deflate=True, no_new_id=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--paper", type=Path, help="Write the finished image files into a manuscript directory")
    args = cli.parse_args()
    sources = HERE / "mlp"
    images = HERE / "figures"
    images.mkdir(exist_ok=True)
    subprocess.run([sys.executable, str(sources/"reproduce.py")], check=True)
    subprocess.run([sys.executable, str(HERE/"reproduce_shakespeare/reproduce.py"), "--figures", str(images)], check=True)
    assemble_shakespeare_figure(images)
    subprocess.run([sys.executable, str(HERE/"numbers/audit_v9_numbers.py"), "--mlp-data", str(sources/"data"),
                    "--muon-rows", str(HERE/"muon/inputs/published_mnist_muon_rows.csv"), "--output", str(HERE/"numbers")], check=True)
    if args.paper:
        project = args.paper.resolve()
        if not any((project/name).is_file() for name in ("optimizer_experiments.tex","RG_Optimizer_Extension.tex")):
            cli.error("--paper must contain the standalone insert or modular optimizer source")
        target = project/"optimizer_images"
        target.mkdir(exist_ok=True)
        shutil.copy2(sources/"figures/optimizer_figures.pdf", project/"optimizer_figures.pdf")
        for stem in ("figure15_accuracy","figure16_erg_gap"):
            for suffix in (".pdf",".png"):
                name = stem + suffix
                shutil.copy2(sources/"figures"/name, target/name)
        for basename in ("shakespeare_sgdm.pdf","shakespeare_modified.pdf","figure19_shakespeare.pdf"):
            shutil.copy2(images/basename,target/basename)


if __name__ == "__main__":
    main()
