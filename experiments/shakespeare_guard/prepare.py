"""Recover the original AdamW best-validation models and verify full character PPL."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import requests
import os
import time
import zipfile

import torch
from model import GPT, GPTConfig

REPO = "CalculatedContent/rg_optimizers"
ROOT = "short_test_adamw_graft/experiments"
REF = "5703e5f10c2551ee6164fad7498c0162216ddc1d"
CORPUS = f"{ROOT}/2026-11-24_five_seeds/experiment_inputs.zip"
RUN = 46328387002
MODEL_SHA = "7c01703240dbec5d554527dc666e35b3df8391d0b117fddc07afcf325a21d11c"
CORPUS_SHA = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
ARCHITECTURE = dict(n_layer=4, n_head=4, n_embd=128, block_size=64,
                    vocab_size=65, dropout=0., bias=False)
# Artifact ID, validation-selected step, validation perplexity, SHA256 of the
# uncompressed checkpoint_latest.pt from the original native 100k continuation.
# See results/completion.json and results/analysis/selected_per_seed.csv at REF.
PINS = {
    1340: (15338921325, 24000, 4.302998372159442,
           "690817050b0b4165577debb351a90b2d9ae9b2af0a380081398f7b74e5b90822"),
    1341: (15340352755, 22000, 4.322149096630893,
           "311e100b327c5e31cd12696294e0d28deb224a005e0f7d779a1279ebb5e353bb"),
    1342: (15341026468, 19000, 4.303519017066775,
           "da182c0b9310e2cca40e7eeb34f6820ce8ac426c826eec3fe44629edfe2f15b6"),
    1343: (15339585283, 17000, 4.341034628389104,
           "82380beb0416a17eb532a3df719be1648b62d643fcebe276ea3568404170d23b"),
    1344: (15340607427, 16500, 4.337125103196502,
           "9731feb10f813dd67790fcb53f7012198f96075436f56ab2018c2765a67939c3"),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def github(path):
    """Read raw bytes without text conversion, stripping auth on redirected hosts."""
    for attempt in range(3):
        try:
            headers={"Accept":"application/vnd.github.raw+json" if path.startswith("contents/") else "application/vnd.github+json"}
            if os.getenv("GH_TOKEN"):
                headers["Authorization"]="Bearer "+os.environ["GH_TOKEN"]
            result=requests.get(f"https://api.github.com/repos/{REPO}/{path}",headers=headers,timeout=120)
            if result.status_code!=200:
                raise requests.RequestException(f"Archive status {result.status_code}")
            return result.content
        except requests.RequestException:
            if attempt == 2: raise
            time.sleep(2 ** attempt)


def raw_file(path):
    return github(f"contents/{path}?ref={REF}")


def original_checkpoint(seed):
    artifact, _, _, digest = PINS[seed]
    remote = f"actions/artifacts/{artifact}/zip"
    try:
        archive = github(remote)
    except requests.RequestException:
        # This permanent copy survives the Actions artifact retention window.
        remote = (f"{ROOT}/2026-11-30_adamw_long100k/results/runs/native/"
                  f"seed_{seed}/checkpoint_100000.zip")
        archive = raw_file(remote)
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        names = [n for n in z.namelist() if n.endswith(".pt")]
        require(len(names) == 1, f"unexpected checkpoint list: {names}")
        raw = z.read(names[0])
    # Historical checkpoints include NumPy RNG and optimizer state. Only
    # deserialize the exact original bytes pinned by the published SHA256.
    require(sha(raw) == digest, f"checkpoint hash mismatch for seed {seed}")
    ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    return ck, dict(source=remote, artifact_id=artifact, member=names[0],
                    archive_sha256=sha(archive), checkpoint_sha256=digest)


@torch.no_grad()
def validation_ppl(model, ids):
    """Reproduce short_test/common.py full_eval with 12 nonoverlapping windows."""
    model.eval()
    n = len(ids) - 1
    loss = 0.0
    for start in range(0, n, 12 * 64):
        size = min(n - start, 12 * 64)
        full = size // 64 * 64
        for offset, length in ((start, full), (start + full, size - full)):
            if length:
                x = ids[offset:offset+length].view(-1, min(64, length))
                y = ids[offset+1:offset+length+1].view_as(x)
                loss += model(x, y)[1].item() * length
    return math.exp(loss / n)


def prepare(seed, validation, out):
    _, step, expected, _ = PINS[seed]
    ck, meta = original_checkpoint(seed)
    ident, p = ck["identity"], ck["progress"]
    require(ident["seed"] == seed and ident["arm"] == "native", "wrong optimizer or seed")
    require(p["step"] == 100000 and p["best_step"] == step, "wrong checkpoint")
    require(abs(math.exp(p["best_loss"]) - expected) < 1e-6, "wrong validation loss")
    state = p["best_state"]
    require(torch.equal(state["transformer.wte.weight"], state["lm_head.weight"]),
            "token embedding/output head mismatch")
    model = GPT(GPTConfig(**ARCHITECTURE))
    model.load_state_dict(state, strict=True)
    measured = validation_ppl(model, validation)
    require(abs(measured - expected) < 1e-4, f"validation PPL {measured} vs {expected}")
    path = out / f"{seed}.pt"
    torch.save(dict(model.state_dict()), path)
    replay = torch.load(path, map_location="cpu", weights_only=True)
    require(all(torch.equal(replay[k], v) for k, v in state.items()), "round trip failed")
    meta.update(seed=seed, optimizer="AdamW", best_step=step, validation_ppl=measured,
                expected_validation_ppl=expected, state_sha256=sha(path.read_bytes()))
    print(json.dumps(meta), flush=True)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=sorted(PINS))
    parser.add_argument("--out", type=Path, default=Path("inputs"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    require(sha(Path(__file__).with_name("model.py").read_bytes()) == MODEL_SHA,
            "model source differs from frozen original")
    with zipfile.ZipFile(io.BytesIO(raw_file(CORPUS))) as z:
        data = z.read("data/input.txt")
    require(sha(data) == CORPUS_SHA, "corpus SHA mismatch")
    (out / "input.txt").write_bytes(data)
    text = data.decode("utf-8")
    vocab = {c: i for i, c in enumerate(sorted(set(text)))}
    require(len(text) == 1115394 and len(vocab) == 65, "corpus length or vocabulary mismatch")
    a, b = int(.9 * len(text)), int(.95 * len(text))
    validation = torch.tensor([vocab[c] for c in text[a:b]], dtype=torch.long)
    seeds = [args.seed] if args.seed is not None else sorted(PINS)
    records = [prepare(s, validation, out) for s in seeds]
    manifest = dict(repo=REPO, ref=REF, run_id=RUN, corpus_archive=CORPUS,
                    corpus_sha256=CORPUS_SHA, model_sha256=MODEL_SHA,
                    architecture=ARCHITECTURE, split_boundaries=[0, a, b, len(text)],
                    torch_version=str(torch.__version__), checkpoints=records)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
