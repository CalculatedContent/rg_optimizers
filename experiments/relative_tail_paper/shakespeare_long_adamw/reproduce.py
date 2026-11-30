"""Rebuild the long Shakespeare AdamW tables and single-panel perplexity plots."""
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT.parent / "shakespeare" / "results" / "original_seeds.csv"


def main():
    manifest = json.loads((ROOT / "sources.json").read_text())
    runs = ROOT / "runs"
    for filename, expected in manifest["source_sha256"].items():
        path = REFERENCE if filename == "sgdm_reference_seed_table" else runs / filename
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input differs from the training archive: {filename}")
    analysis = ROOT / "analyze_cohort.py"
    if sha256(analysis.read_bytes()).hexdigest() != manifest["analysis_script_sha256"]:
        raise ValueError("Analysis script differs from the pinned source")

    # The training driver also renders SGDM. The paper's existing Shakespeare
    # study already reproduces that figure, so we publish only the two new plots.
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory() as tmp:
        report = Path(tmp)
        subprocess.run([sys.executable, str(analysis), "--runs", str(runs),
                        "--output", str(report), "--sgdm-seeds", str(REFERENCE)], check=True)
        included = sorted(report.glob("*.csv")) + [report / "analysis_manifest.json"]
        for arm in ("native", "modified"):
            included.extend(report / f"{arm}_test_vs_relative_alpha.{ext}" for ext in ("pdf", "png"))
        for path in included:
            copyfile(path, output / path.name)
    print(f"Rebuilt {len(included)} long-run tables, manifest and figures in {output}")


if __name__ == "__main__":
    main()
