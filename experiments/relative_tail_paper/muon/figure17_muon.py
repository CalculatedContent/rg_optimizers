"""Rebuild the published one-run MNIST comparison and audit its printed checkpoints."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PNG_NAME = "archived_mnist_muon_panel.png"
PNG_URL = ("https://raw.githubusercontent.com/CalculatedContent/rg_theory_paper_arxiv/"
           "2d5e752c65188bf8a194163a01b76839b516252d/figures/figure9_mnist_optimizer_comparison_panelgrid.png")
NB_URL = ("https://raw.githubusercontent.com/CalculatedContent/WeightWatcher-Examples/"
          "098c7626261b0134ba1e2124744b92051fc0c4b4/AdamWvsMuon.ipynb")
PNG_SHA = "a0902921a60c29c37800cc0d6e5ae224ac07acdbb1fcc6af4d1a376a275bf811"
NB_SHA = "bacc606616dfa7136a85cdb35b341950a3f9961d873c4d6ad2694b342111262b"
COLUMNS = ["optimizer", "seed", "epoch", "train_accuracy", "test_accuracy",
           "alpha_fc1", "alpha_fc2", "alpha_fc3"]
ROW = re.compile(r"^\s*\d+\s+(adamw|muon)\s+(\d+)\s+" + r"\s+".join([r"(\d+\.\d+)"] * 5) + r"\s*$")


def verified(content, digest):
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError("The file does not match the archived SHA-256 digest.")
    return content


def save_displayed_rows(raw_notebook, inputs):
    notebook = json.loads(verified(raw_notebook, NB_SHA))
    rows = {}
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            plain = output.get("data", {}).get("text/plain", [])
            for line in "".join(plain).splitlines():
                hit = ROW.match(line)
                if hit:
                    optimizer, epoch, *numbers = hit.groups()
                    rows[(optimizer, int(epoch))] = [optimizer, "1337", epoch, *numbers]
    if len(rows) != 11:
        raise ValueError("Expected eleven unique displayed optimizer/epoch rows.")
    with (inputs / "published_mnist_muon_rows.csv").open("w", newline="") as table:
        writer = csv.writer(table)
        writer.writerow(COLUMNS)
        writer.writerows(row for _, row in sorted(rows.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE / "inputs")
    parser.add_argument("--figures", type=Path, default=HERE / "figures")
    parser.add_argument("--refresh", action="store_true", help="Download pinned originals and rebuild the audit CSV.")
    parser.add_argument("--notebook", type=Path, help="Rebuild the audit CSV from a local copy of the pinned notebook.")
    args = parser.parse_args()
    args.inputs.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    source = args.inputs / PNG_NAME
    if args.refresh:
        with urlopen(PNG_URL, timeout=60) as response:
            source.write_bytes(verified(response.read(), PNG_SHA))
        with urlopen(NB_URL, timeout=60) as response:
            save_displayed_rows(response.read(), args.inputs)
    elif args.notebook:
        save_displayed_rows(args.notebook.read_bytes(), args.inputs)
    verified(source.read_bytes(), PNG_SHA)
    with Image.open(source) as im:
        pixels = np.asarray(im.convert("RGB"))
    # Preserve all source pixels in PDF. Add a separate sample-size label below the panels.
    height, width = pixels.shape[:2]
    fig_width = 7.0
    image_height = fig_width * height / width
    footer_height = 0.18
    fig_height = image_height + footer_height
    fig = plt.figure(figsize=(fig_width, fig_height), facecolor="white")
    ax = fig.add_axes([0, footer_height / fig_height, 1, image_height / fig_height])
    ax.imshow(pixels, interpolation="none", aspect="auto")
    ax.axis("off")
    fig.text(0.50, 0.46 * footer_height / fig_height, "Each curve follows one run.",
             ha="center", va="center", fontsize=9, color="#243342")
    for ext in ("pdf", "png"):
        metadata = {"CreationDate": None, "ModDate": None} if ext == "pdf" else {}
        fig.savefig(args.figures / f"figure17_muon_long.{ext}", dpi=360, facecolor="white",
                    metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    main()
