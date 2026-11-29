"""Extract original three-seed summary rows from the pinned executed notebook."""
import argparse
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ("https://raw.githubusercontent.com/CalculatedContent/rg_optimizers/"
            "46f8c4e50380a1c87e7f23280d6e14ff70cacefd/baseline/notebooks/"
            "MNIST_MLP3_SGD_Momentum_Muon_Horizon_Optimized.out.ipynb")
DIGEST = "abe2c42357c5f58d81db5273f943c97ef3c12c463a41fa89073b1bbe598b95e6"
FIELDS = ["layer", "epoch", "metric", "n", "mean", "std", "sem", "minimum", "maximum",
          "confidence", "ci_low", "ci_high"]


def extract(data):
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("The notebook differs from the pinned source")
    nb = json.loads(data)
    for cell in nb["cells"]:
        if "suite.spectral_summary[" not in "".join(cell.get("source", [])):
            continue
        for output in cell.get("outputs", []):
            html = "".join(output.get("data", {}).get("text/html", []))
            if not html:
                continue
            df = pd.read_html(StringIO(html))[0]
            df = df.loc[df.metric.isin(["alpha", "ERG_gap"]), FIELDS]
            df = df.sort_values(["metric", "layer", "epoch"]).reset_index(drop=True)
            assert len(df) == 186 and df.n.eq(3).all()
            assert not df.duplicated(["metric", "layer", "epoch"]).any()
            assert all(list(g.epoch) == list(range(31)) for _, g in df.groupby(["metric", "layer"]))
            assert np.allclose(df["std"] / np.sqrt(df.n), df["sem"], atol=1e-6)
            return df
    raise ValueError("The executed notebook contains no spectral summary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, help="optional local copy of the pinned notebook")
    args = parser.parse_args()
    if args.notebook:
        raw = args.notebook.read_bytes()
    else:
        with urlopen(NOTEBOOK, timeout=90) as response:
            raw = response.read()
    out = ROOT / "inputs" / "muon30_seed_summary.csv"
    out.parent.mkdir(exist_ok=True)
    extract(raw).to_csv(out, index=False)
    print(out)
