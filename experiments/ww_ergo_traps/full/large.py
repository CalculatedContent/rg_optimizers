"""ERGO shard 1 trap counts, with a bounded-memory random spectrum.

Use 'python large.py smoke', 'python large.py output', or
'python large.py tok_embeddings'.  One process per runner. No shard file is
written. A single full FP64 input copy exceeds the available RAM, and these
two matrices exceed the public API's default max_N. Use the same global
entry permutation and the unmodified WeightWatcher.mp_fit on the complete
randomized Gram spectrum. This does not compute the unpermuted spectrum,
the alpha estimate, or rand_distance. Only the small parity checks run
WeightWatcher.analyze. No WeightWatcher code is patched.
"""
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import struct
import sys
import tempfile
import time

import numpy as np
from scipy.linalg import eigvalsh
from scipy.linalg.blas import dsyrk

SHARD = "model-00001-of-00065.safetensors"
HEADER_SHA = "738ba7edbcb094062bd71bca7d222badf17acd8edf0e798ce14b75af0a5c7506"
EXPECTED_WW = "8a82ea0e8c9e46c3f347499b74e16080ef19e474"
EXPECTED_REV = "173c7520f36aca27fd694aeb5835c42b1a182827"
SEEDS = {"output": 912202601, "tok_embeddings": 912202602}
STORAGE = {"F32": np.dtype("<f4"), "BF16": np.dtype("<u2")}
BYTE_OFFSETS = {"output": (32768, 4295000064),
                "tok_embeddings": (4295000064, 12884934656)}
CHUNK = 128 * 1024 * 1024
OVERLAP = 256


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def peak_mib():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def unpack(bits):
    """Decode only the current tile. WW on CPU upcasts BF16 to float32."""
    if bits.dtype == STORAGE["BF16"]:
        return np.left_shift(bits, 16, dtype=np.uint32).view(np.float32)
    check(bits.dtype == STORAGE["F32"], "unknown input encoding")
    return bits


def fetch(role):
    from scan import REPO, REV, read
    check(REPO == "Amazon-FMR/Ergo-bf16" and REV == EXPECTED_REV, "wrong checkpoint")
    n, = struct.unpack("<Q", read(SHARD, 0, 8))
    check(n == 1048576, "unexpected shard header length")
    raw_header = read(SHARD, 8, n + 8)
    check(hashlib.sha256(raw_header).hexdigest() == HEADER_SHA, "shard header changed")
    key = role + ".weight"
    entry = json.loads(raw_header)[key]
    kind = entry["dtype"]
    check(kind == ("F32" if role == "tok_embeddings" else "BF16"), "unexpected dtype")
    check(entry["shape"] == [262144, 8192], "unexpected matrix shape")
    check(tuple(entry["data_offsets"]) == BYTE_OFFSETS[role], "unexpected tensor range")
    start, stop = (x + n + 8 for x in entry["data_offsets"])
    mat = np.empty(entry["shape"], dtype=STORAGE[kind], order="C")
    check(mat.nbytes == stop - start, "size mismatch")
    buf = memoryview(mat).cast("B")
    digest = hashlib.sha256()
    trace = 0.
    for i, pos in enumerate(range(start, stop, CHUNK)):
        end = min(pos + CHUNK, stop)
        overlap = min(OVERLAP, pos - start)
        # scan.read validates HTTP 206, Content-Range and length, and retries
        # transient failures with exponential backoff. Never accept whole shards.
        for attempt in range(2):
            pad = min(overlap + 64 * attempt, pos - start)
            data = read(SHARD, pos - pad, end)
            if len(data) == end - pos + pad and data[:pad] == buf[pos-start-pad:pos-start]:
                break
            if attempt:
                raise IOError("source byte overlap mismatch at %d" % pos)
        part = memoryview(data)[pad:]
        digest.update(part)
        buf[pos-start:end-start] = part
        # Accumulate the pre-shuffle squared Frobenius norm for a separate
        # trace check. Smaller verification tiles cap the decode workspace.
        for j in range(0, len(part), 8 * 1024**2):
            x = unpack(np.frombuffer(part[j:j+8*1024**2], dtype=mat.dtype))
            check(np.isfinite(x).all(), "nonfinite matrix entry")
            trace += float(np.einsum("i,i->", x, x, dtype=np.float64))
            del x
        del part, data
        if i % 4 == 0 or end == stop:
            print(role, "read", end-start, "of", stop-start, "bytes, peak MiB", peak_mib(), flush=True)
    for center in (start + 16384, (start+stop)//2, stop - 16384):
        check(read(SHARD, center-128, center+128) == buf[center-start-128:center-start+128],
              "source subrange verification failed")
    sha = digest.hexdigest()
    check(hashlib.sha256(buf).hexdigest() == sha, "in-memory bytes differ from source")
    info = dict(name=role, shard=1, source=SHARD, tensor=key, repo=REPO, revision=REV,
                dtype=kind, shape=entry["shape"], byte_start=start, byte_stop=stop,
                sha256=sha, header_sha256=HEADER_SHA, trace=trace)
    return mat, info


def shuffled_spectrum(mat, seed, tile=2048):
    """Consume a contiguous input in place. Never allocate a full index vector."""
    n, m = mat.shape
    check(n >= m and mat.flags.c_contiguous, "require row-major tall matrix")
    t = time.monotonic()
    # Same legacy RandomState and C-order flattening used by random_eigenvalues.
    # BF16 values can be shuffled as 16-bit words without changing the permutation.
    np.random.seed(seed)
    np.random.shuffle(mat.reshape(-1))
    verbose = n >= 65536
    if verbose:
        print("global shuffle seconds", time.monotonic()-t, "peak MiB", peak_mib(), flush=True)
    gram = np.zeros((m, m), dtype=np.float64, order="F")
    for i in range(0, n, tile):
        block = unpack(mat[i:i+tile]).astype(np.float64, order="C", copy=False)
        # The transpose is a Fortran view. Only the lower triangle is used.
        gram = dsyrk(1., block.T, beta=1., c=gram, lower=1, overwrite_c=1)
        del block
        if verbose and ((i+tile) % (tile*8) == 0 or i+tile >= n):
            print("Gram rows", min(i+tile, n), "/", n, "peak MiB", peak_mib(), flush=True)
    trace = float(np.trace(gram))
    lam = eigvalsh(gram, lower=True, overwrite_a=True, check_finite=False, driver="evd")
    check(lam.shape == (m,) and np.isfinite(lam).all() and lam[-1] > 0, "invalid random spectrum")
    check(lam[0] >= -1.e-11 * lam[-1], "Gram matrix not positive semidefinite")
    np.maximum(lam, 0., out=lam)
    check(math.isclose(float(lam.sum()), trace, rel_tol=2e-11), "trace lost in diagonalization")
    return lam


def fit(watcher, lam, n, name):
    m = len(lam)
    # The random MP fit only uses the randomized spectrum when plotting is off.
    count, sigma, sr, lo, hi, scale = watcher.mp_fit(
        evals=lam, N=n, M=m, rf=1, layer_name=name, layer_id=0, plot_id=0,
        plot=False, savefig=False, savedir=".", color="darkorchid", hist_alpha=.55,
        rescale=True, orig_evals=None, randomize=True)
    check(count >= 0 and hi > 0 and scale > 0, "invalid randomized MP fit")
    # Repeat the finite-size cutoff check in original eigenvalue units.
    cutoff = hi + (m/n)**.25 * (hi/m)**(1./3.) / scale**(4./3.)
    ranks = (np.flatnonzero(lam[::-1] > cutoff) + 1).tolist()
    check(len(ranks) == count, "MP threshold/WW count disagree")
    return dict(M=m, N=n, num_traps=int(count), rand_num_spikes=int(count),
                max_rand_eval=float(lam[-1]), rand_bulk_max=float(hi),
                rand_bulk_min=float(lo), rand_mp_softrank=float(sr),
                rand_sigma_mp=float(sigma), rand_W_scale=float(scale),
                trap_threshold=float(cutoff), max_over_threshold=float(lam[-1] / cutoff),
                shuffled_spike_ranks_1based=ranks, shuffled_eigenvalues_desc=lam[::-1].tolist())


def smoke(ww):
    """Compare the entire spectrum and native API diagnostics for both storage types."""
    import torch
    from safetensors.torch import save_file
    rows = []
    for i, kind in enumerate(("BF16", "F32")):
        seed = 16331 + i
        rng = np.random.default_rng(2707 + i)
        x = rng.standard_normal((4096, 128), dtype=np.float32) / np.float32(64)
        if i:
            x[0, 0] = 3.0  # spike control
        tensor = torch.from_numpy(x)
        if kind == "BF16":
            tensor = tensor.to(torch.bfloat16)
            raw = tensor.view(torch.uint16).numpy().copy()
        else:
            raw = x.copy()
        with tempfile.TemporaryDirectory() as tmp:
            save_file({"test.weight": tensor}, str(Path(tmp) / "model.safetensors"))
            watcher = ww.WeightWatcher(model=tmp)
            layer_id = int(watcher.describe().iloc[0]["layer_id"])
            np.random.seed(seed)
            torch.manual_seed(seed)
            native = watcher.analyze(layers=[layer_id], traps=True, plot=False)
            check(len(native) == 1, "missing smoke row")
            row = native.iloc[0]
            np.random.seed(seed)
            reference = watcher.random_eigenvalues([tensor.float().numpy()], x.shape[1], 1)
            values = shuffled_spectrum(raw, seed, tile=256)
            np.testing.assert_allclose(values, reference, rtol=1e-9, atol=1e-11)
            got = fit(watcher, values, len(x), "test")
            compare = ("max_rand_eval", "rand_bulk_min", "rand_bulk_max", "rand_sigma_mp",
                       "rand_W_scale", "rand_mp_softrank")
            for k in compare:
                check(np.isclose(float(row[k]), got[k], rtol=2e-7, atol=1e-10), k+" parity")
            check(int(row.num_traps) == int(row.rand_num_spikes) == got["num_traps"],
                  "public API and streamed counts disagree")
            if i:
                check(got["num_traps"] > 0, "spike control missed")
            rows.append(dict(dtype=kind, seed=seed, shape=list(x.shape),
                             analyze_count=int(row.num_traps), streamed_count=got["num_traps"],
                             max_abs_eigenvalue_error=float(np.max(abs(reference-values))),
                             analyze={k: float(row[k]) for k in compare},
                             streamed={k: got[k] for k in compare}))
    print("smoke", json.dumps(rows), flush=True)
    return rows


def main(role):
    import torch
    import weightwatcher as ww
    from scan import WW_SHA
    check(ww.__version__ == "0.9.3" and WW_SHA == EXPECTED_WW, "incorrect WW source")
    check(os.environ.get("WW_SHA", WW_SHA) == WW_SHA, "WW SHA mismatch")
    check(role in ("smoke", *SEEDS), "usage: python large.py smoke|output|tok_embeddings")
    start = time.monotonic()
    evidence = smoke(ww)
    if role == "smoke":
        return
    gc.collect()
    torch.set_num_threads(1)
    mat, meta = fetch(role)
    seed = SEEDS[role]
    n = mat.shape[0]
    lam = shuffled_spectrum(mat, seed)
    del mat
    gc.collect()
    check(math.isclose(float(lam.sum()), meta["trace"], rel_tol=2e-10),
          "shuffled energy does not match source")
    result = fit(ww.WeightWatcher(), lam, n, role)
    result.update(meta)
    result.update(seed=seed, weightwatcher=ww.__version__, ww_sha=WW_SHA,
                  method="numpy_shuffle_float64_streamed_gram_weightwatcher_mp_fit",
                  smoke=evidence, seconds=time.monotonic()-start, peak_MiB=peak_mib())
    out = Path("out")
    out.mkdir(exist_ok=True)
    temp = out / (role + ".tmp")
    temp.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    temp.replace(out / (role + ".json"))
    print("completed", role, result["num_traps"], "traps, peak MiB", result["peak_MiB"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
