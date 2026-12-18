"""Fetch immutable source and input bytes. Verify all Git blobs before use."""
from pathlib import Path
import hashlib
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE / "pinned"
REF = "13301de90abbefe97aafc47989fe060d699aea3b"
SPECTRA = "9e3a78f2df21251d6e21cf2a6bdeba5cda758c56"
MLE = "6dd28143c5296a792ddd9a94c0f7d993202584ff"
WW = {
    "WW_fit_backends": "1046f64102f824cd123f1498a16d88f9ada64bfd",
    "WW_powerlaw": "d44fc97f174d13d2248d5197e5bdcc318b60c0ce",
    "WW_sharp_mp": "5f0246da1fb33c9d004fffa6a1e6f47e63443665",
    "WW_silverstein": "106fac28e9a5cf6445df6493b644f66d0cd6c2e3",
    "constants": "c00276e1dcce0cddd13590fba546389bd8d6ad41",
}
SOURCES = {
    "plan.csv": "a7fec223e1cd09bdfabbccb88aab5290c9823f46",
    "spectra.npz": "89c6e855b7a2c4462dc7644abe107bb785f1465e",
    "mle.py": "1e3871658147dec57ef901f9a5ac9fc7127b7422",
    "mle.c": "5d7a105ecb0d827bd9499921d14905d0bdb2af36",
}


def verify(download=False):
    inputs = dict(SOURCES)
    inputs.update({f"weightwatcher/{name}.py": blob for name, blob in WW.items()})
    for name, blob in inputs.items():
        dest = BASE / name
        if download and not dest.exists():
            if name.startswith("weightwatcher/"):
                src = f"WeightWatcher/{REF}"
            elif name.startswith("mle."):
                src = f"rg_optimizers/{MLE}/experiments/estimator_paper_followup/real_thamm"
            else:
                src = f"rg_optimizers/{SPECTRA}/experiments/silverstein_stability/paper092"
            url = f"https://raw.githubusercontent.com/CalculatedContent/{src}/{name}"
            dest.parent.mkdir(exist_ok=True, parents=True)
            subprocess.run(["curl", "-fsSL", "--retry", "4", "-o", str(dest), url], check=True)
        b = dest.read_bytes()
        if hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest() != blob:
            raise ValueError(f"Git blob mismatch for {name}")


if __name__ == "__main__":
    verify(download=True)
    subprocess.run(["cc","-O3","-fPIC","-shared","mle.c","-o","mle_native.so","-lm"], cwd=BASE,check=True)
    print("Verified 0.9.3 estimator source", REF, "and frozen spectra", SPECTRA)
