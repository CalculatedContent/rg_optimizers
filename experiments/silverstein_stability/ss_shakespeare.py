"""Tiny Shakespeare offline power spectra from original RG optimizer checkpoints.

To rebuild the frozen panel, download the five GitHub Actions artifacts below
as <artifact_id>.zip using the authenticated GitHub artifact ZIP endpoint for
CalculatedContent/rg_optimizers, then run

    OPENBLAS_NUM_THREADS=1 python ss_shakespeare.py /path/to/archives rebuilt.npz

Rebuilding uses NumPy 2 and CPU PyTorch (tested with 2.3.5 and 2.16.0+cpu,
respectively). Only NumPy is needed for a normal offline benchmark. Archive
expiry does not affect the included spectra. The two long Muon schedules share
one initial seed. Their final steps are the actual last.pt checkpoints.
"""
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

PANEL = (
    # optimizer, arm, seed, run ID, artifact ID, SHA256, training steps
    ("sgdm", "baseline", 1340, 48641625757, 16453657998,
     "7db337836f737f08d5b1c13ccd35e766062385d0f9bc5803fee827317683bb93", (2000, 20000)),
    ("sgdm", "baseline", 1341, 48641625757, 16453657998,
     "7db337836f737f08d5b1c13ccd35e766062385d0f9bc5803fee827317683bb93", (2000, 20000)),
    ("adamw", "baseline", 1340, 45393623223, 14921440447,
     "c71f5d35cf63713fc05f025dfa433537fd9dbbf57fd40668118cd4b45b0310d8", (2000, 20000)),
    ("adamw", "baseline", 1341, 45393623223, 14921465725,
     "e9cb076a4bda12bade5a25753cf5cd111c6bdf542af30833a67458dc4b0dc430", (2000, 20000)),
    ("muon", "control", 1340, 48003391297, 16168360253,
     "affc1acd8538030a13985d367fb77b94ba21afedbc5b704dcfa525b9d96463c8", (20000, 547250)),
    ("muon", "momentum99", 1340, 48003391297, 16167278030,
     "3dd4719c092dfd1200c1f62f95afb7e44ceb7ccb8ad164b84d8b345872088ec0", (20000, 670750)),
)
ROLES = ("Q", "K", "V", "O", "mlp_up", "mlp_down")
FILE = "ss_shakespeare.npz"


def _require(test, description):
    if not test:
        raise ValueError(description)


def _meta(item, step, block, family, checkpoint_hash):
    opt, arm, seed, run, artifact, _, _ = item
    return dict(
        case=f"shakespeare_{opt}_{arm}_s{seed}_t{step}_b{block}_{family}",
        dataset="shakespeare", model=f"tiny_gpt_{opt}_{arm}", optimizer=opt,
        arm=arm, seed=seed, step=step, family=family, block=str(block), m=128,
        n=512 if family.startswith("mlp") else 128,
        source=f"https://github.com/CalculatedContent/rg_optimizers/actions/runs/{run}/artifacts/{artifact}",
        checkpoint_sha256=checkpoint_hash,
    )


def iter_cases(dataset, cache):
    """Yield spectra with all modes preserved, including any rank failures."""
    _require(dataset == "shakespeare", dataset)
    locations = [Path(cache) / FILE, Path(__file__).with_name(FILE)]
    path = next((p for p in locations if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(str(locations))
    _require(hashlib.sha256(path.read_bytes()).hexdigest() ==
             "b4d8fb263b9d71ab159c215c054d3b112b793e31444bd5e7aef5f36bdb2e0964",
             "Shakespeare spectrum digest mismatch")
    with np.load(path, allow_pickle=False) as pack:
        x = pack["evals"]
        hashes = pack["checkpoint_sha256"].tolist()
    _require(x.shape == (12, 4, 6, 128) and x.dtype == np.float64, "wrong Shakespeare panel shape or dtype")
    _require(np.isfinite(x).all() and (x >= 0).all() and (np.diff(x, axis=-1) >= 0).all(),
             "invalid Shakespeare spectra")
    _require(len(hashes) == len(set(hashes)) == 12 and all(len(h) == 64 for h in hashes),
             "missing or duplicate checkpoint")
    index = 0
    for item in PANEL:
        for step in item[-1]:
            for b in range(4):
                for j, family in enumerate(ROLES):
                    yield _meta(item, step, b, family, hashes[index]), x[index, b, j].copy()
            index += 1


def _state(z, item, step):
    opt, arm, seed = item[:3]
    if opt == "sgdm":
        folder = f"seed_{seed}/"
        tag = {2000: "early", 20000: "final"}[step]
        check = json.loads(z.read(folder + "checks.json"))
        _require(check["seed"] == seed and abs(check[tag]["loss"] - check[tag]["recorded"]) < 1e-5,
                 "SGDM validation mismatch")
        raw = z.read(folder + tag + ".npz")
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            state = dict(data)
        return state, hashlib.sha256(raw).hexdigest()

    import torch
    if opt == "adamw":
        name = f"checkpoint_{step}.pt"
        with zipfile.ZipFile(io.BytesIO(z.read("checkpoints.zip"))) as inner:
            raw = inner.read(name)
        _require(hashlib.sha256(raw).hexdigest() == json.loads(z.read("checkpoint_hashes.json"))[name],
                 "AdamW checkpoint SHA mismatch")
    else:
        design = json.loads(z.read("design.json"))
        _require((design["config"], design["seed"]) == (arm, seed), "Muon config mismatch")
        name = f"weights/step_{step:06d}.pt" if step == 20000 else f"muon/seed_{seed}/last.pt"
        raw = z.read(name)
    # Original checkpoints contain the NumPy RNG state in addition to tensors.
    rng_types = [np.ndarray, np._core.multiarray._reconstruct, np.dtype, type(np.dtype("uint32"))]
    with torch.serialization.safe_globals(rng_types):
        state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if not name.startswith("weights/"):
        identity = state["identity"]
        _require((identity["arm"], identity["seed"], state["progress"]["step"]) == (opt, seed, step),
                 "checkpoint identity or step mismatch")
        state = state["model"]
    return {k: v.detach().numpy() for k, v in state.items()}, hashlib.sha256(raw).hexdigest()


def build(folder, output):
    """Extract just singular spectra and checkpoint identifiers, never raw weights."""
    spectra, hashes = [], []
    for item in PANEL:
        artifact, expected, steps = item[-3:]
        path = Path(folder) / f"{artifact}.zip"
        with path.open("rb") as f:
            _require(hashlib.file_digest(f, "sha256").hexdigest() == expected, f"bad artifact {artifact}")
        with zipfile.ZipFile(path) as z:
            for step in steps:
                state, digest = _state(z, item, step)
                hashes.append(digest)
                blocks = []
                for b in range(4):
                    prefix = f"transformer.h.{b}."
                    qkv = np.split(state[prefix + "attn.c_attn.weight"], 3, axis=0)
                    mats = [*qkv, state[prefix + "attn.c_proj.weight"],
                            state[prefix + "mlp.c_fc.weight"], state[prefix + "mlp.c_proj.weight"]]
                    row = []
                    for family, weight in zip(ROLES, mats, strict=True):
                        shape = {"mlp_up": (512, 128), "mlp_down": (128, 512)}.get(family, (128, 128))
                        _require(weight.shape == shape, f"unexpected {family} dimensions")
                        w = np.asarray(weight, dtype=np.float64)
                        ev = np.linalg.svd(w, compute_uv=False)[::-1] ** 2
                        _require(np.isclose(ev.sum(), np.square(w).sum(), rtol=1e-12, atol=0), "trace mismatch")
                        row.append(ev)
                    blocks.append(row)
                spectra.append(blocks)
    np.savez_compressed(output, evals=np.array(spectra), checkpoint_sha256=np.array(hashes))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.folder, args.output)
