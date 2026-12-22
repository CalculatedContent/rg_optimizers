"""Choose rank-k projectors using only the development splits and freeze them."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import log_softmax

from singles import Basis, Singles, replace
from train import data
from wwpkg.WW_sharp_mp import fit_sharp_mp

# Fixed before evaluation. Zero retains the unrotated SVD.
ETAS = (0., 1e-5, 3e-5, .0001, .0003, .001, .003, .01, .03, .1, .3, 1., 3., 10.)
RANKS = (4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192)


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scorer(p, i, validation):
    x, y = validation
    if i == 2:
        x = np.maximum(x @ p[0].T + p[1], 0)

    def score(L, R):
        h = np.maximum((x @ R.T) @ L.T + p[i+1], 0)
        if i == 0:
            h = np.maximum(h @ p[2].T + p[3], 0)
        logits = h @ p[4].T + p[5]
        ce = -log_softmax(logits, axis=1)[np.arange(len(y)), y].mean()
        return int(np.sum(logits.argmax(1) != y)), float(ce)
    return score


def freeze(out, dataset, seed):
    with np.load(out / "weights.npz") as archive:
        p = [archive[f"arr_{i}"].astype(float) for i in range(6)]
    _, calibration, validation = data(dataset)
    del _
    calibration = calibration[0].astype(float), calibration[1]
    validation = validation[0].astype(float), validation[1]
    bases, fits = {}, {}
    for i, layer in [(0, "FC1"), (2, "FC2")]:
        basis = bases[i] = Basis.decompose(p[i])
        fit = fits[layer] = fit_sharp_mp(basis.s**2, p[i].shape, backend="cpu")
        k = fit["posterior_k"]
        # This particular gap model requires a separated, contiguous leading set.
        if not (fit["converged"] and 1 < k < len(basis.s) and
                fit["posterior_indices"] == list(range(k))):
            raise ValueError(f"Unsupported Slope-MP reference for {layer}: {fit}")
        print(dataset, layer, "k", k, "alpha", fit["alpha"], "bound", fit["alpha_at_bound"])

    models, occupations, grid, checks = [], [], [], []
    factors, amplitudes, selected = {}, {}, {}

    def model(method, layers, primary, one=None, two=None):
        m = dict(id=f"{method}_{layers}", method=method, layers=layers,
                 rank1=len(bases[0].s), rank2=len(bases[2].s), primary=int(primary),
                 fc1=None, fc2=None, eta1=0., eta2=0.)
        for j, key in enumerate((one, two), 1):
            if key is not None:
                m["fc" + str(j)] = key
                m["rank" + str(j)] = factors[key + "_L"].shape[1]
                m["eta" + str(j)] = selected[key]
        m["id"] += f"_{m['rank1']}_{m['rank2']}"
        models.append(m)

    def choose(context, i, k, primary, order=""):
        basis = bases[i]
        layer = "FC1" if i == 0 else "FC2"
        op = Singles(basis, k, context, i, calibration)
        score = scorer(context, i, validation)
        occ, keys = {}, {}
        for method in (("ccc",) if order else ("svd", "first", "ccc")):
            key = keys[method] = f"{method}{order}_{layer}_k{k}"
            candidates = []
            for eta in ((0.,) if method == "svd" else ETAS):
                C = op.solve(method, eta)
                errors, ce = score(*basis.factors(C))
                candidates.append((errors, ce, eta, C))
            errors, ce, eta, C = min(candidates, key=lambda r: r[:3])
            selected[key] = eta
            for ne, loss, a, _ in candidates:
                grid.append(dict(dataset=dataset, seed=seed, key=key, layer=layer, rank=k,
                                 method=method, order=order, primary=int(primary),
                                 eta=a, validation_errors=ne, validation_ce=loss, chosen=int(a == eta)))
            factors[key + "_L"], factors[key + "_R"] = basis.factors(C)
            occ[method] = np.sum(C**2, axis=1)
            assert np.isclose(occ[method].sum(), k, atol=1e-9, rtol=0)
            if method == "ccc":
                diag, z, K = op.verify(C, eta, context, i, calibration)
                checks.append(dict(key=key, layer=layer, rank=k, primary=int(primary), **diag))
                amplitudes[key + "_z"] = z
                amplitudes[key + "_Kbt"] = K
                amplitudes[key + "_Hbt"] = op.block
                print(key, "eta", eta, "validation errors", errors, "of", len(validation[1]))
        if not order:
            for j, lam in enumerate(basis.s**2):
                occupations.append(dict(dataset=dataset, seed=seed, layer=layer, rank=k,
                                        primary=int(primary), index=j, eigenvalue=lam,
                                        **{m: arr[j] for m, arr in occ.items()}))
        return keys

    model("dense", "dense", True)
    main = {}
    for i, layer in [(0, "FC1"), (2, "FC2")]:
        tail = fits[layer]["posterior_k"]
        for k in sorted(set(RANKS) | {tail}):
            keys = choose(p, i, k, k == tail)
            for method, key in keys.items():
                model(method, layer, k == tail, **{("one" if i == 0 else "two"): key})
            if k == tail:
                main[i] = keys
    for method in ("svd", "first", "ccc"):
        model(method, "both", True, main[0][method], main[2][method])

    # Keep the first solution unchanged. Recompute only the second in context.
    for i, j, order in [(0, 2, "12"), (2, 0, "21")]:
        first = main[i]["ccc"]
        q = replace(p, i, factors[first + "_L"] @ factors[first + "_R"])
        k = fits["FC2" if j == 2 else "FC1"]["posterior_k"]
        pair = {i: first, j: choose(q, j, k, True, order)["ccc"]}
        model("adaptive", order, True, pair[0], pair[2])

    write_csv(out / "occupations.csv", occupations)
    write_csv(out / "validation.csv", grid)
    write_csv(out / "diagnostics.csv", checks)
    np.savez(out / "factors.npz", **factors)
    np.savez(out / "amplitudes.npz", **amplitudes)
    spec = dict(dataset=dataset, seed=seed, fits=fits, models=models, grid=ETAS,
                selector="lexicographic validation errors, cross-entropy, eta")
    for stem in ("weights", "factors"):
        spec[stem + "_sha256"] = hashlib.sha256((out / (stem + ".npz")).read_bytes()).hexdigest()
    (out / "frozen.json").write_text(json.dumps(spec, indent=2, allow_nan=False) + "\n")
    print("Frozen", len(models), "models before test inference")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    name, seed = folder.name.rsplit("-", 1)
    freeze(folder, name, int(seed))
