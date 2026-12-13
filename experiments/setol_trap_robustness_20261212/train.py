"""Reproduce the SETOL MLP3 learning-rate trap and test its recurrence.

Training follows WW_MLP3_LearningRates.ipynb (Keras SGD and mean sparse
categorical CE). The analysis uses the exact WeightWatcher PR #405 revision.
No traps are injected into the weights; the learning rate is the intervention.
"""
import argparse
import hashlib
import json
import logging
import os
from collections import OrderedDict
from pathlib import Path
from time import monotonic

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.linalg
import tensorflow as tf
import torch
from torch import nn
import weightwatcher as ww
from weightwatcher import RMT_Util as rmt

LAYER_NAMES = ("FC1", "FC2", "FC3")
DIMS = ((784, 300), (300, 100), (100, 10))
WW_COMMIT = "a3411db11b299f3a2ac16164e938da00b0d772e5"
NOTEBOOK = "https://github.com/CalculatedContent/WeightWatcher-examples/blob/098c7626261b0134ba1e2124744b92051fc0c4b4/WW_MLP3_LearningRates.ipynb"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(weights):
    h = hashlib.sha256()
    for w in weights:
        h.update(np.ascontiguousarray(w).tobytes())
    return h.hexdigest()


def build_model(seed, lr):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    init = tf.keras.initializers.GlorotNormal(seed=seed)
    model = tf.keras.Sequential([
        tf.keras.layers.Flatten(input_shape=(28, 28)),
        tf.keras.layers.Dense(300, activation="relu", kernel_initializer=init),
        tf.keras.layers.Dense(100, activation="relu", kernel_initializer=init),
        tf.keras.layers.Dense(10, activation="softmax", kernel_initializer=init),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate=lr, momentum=0.0),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(
            reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    assert [w.shape for w in model.get_weights()[::2]] == list(DIMS)
    return model


def mirror(weights):
    """Read-only Keras-to-PyTorch weight adapter for the spectral diagnostics."""
    layers = OrderedDict()
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        for i, (name, (nin, nout)) in enumerate(zip(LAYER_NAMES, DIMS)):
            kernel, bias = weights[2*i:2*i+2]
            assert kernel.shape == (nin, nout)
            layer = nn.Linear(nin, nout)
            layer.weight.copy_(torch.from_numpy(np.ascontiguousarray(kernel.T)))
            layer.bias.copy_(torch.from_numpy(np.ascontiguousarray(bias)))
            np.testing.assert_array_equal(layer.weight.detach().numpy(), kernel.T)
            layers[name] = layer
    return nn.Sequential(layers).eval()


def screen_fc1(weights, seed, fitter):
    """One reproducible, independent FC1 shuffle with the existing MP/TW fit.

    Use raw squared singular values for the detector; divide by N only for the
    displayed ESD, including the MP and TW-corrected edges.
    """
    w = np.ascontiguousarray(weights[0].T, dtype=np.float64)
    n, m = max(w.shape), min(w.shape)
    q = n / m
    shuffled, _ = rmt.permute_matrix(w, rng=np.random.RandomState(seed))
    original = np.sort(scipy.linalg.svdvals(w) ** 2)
    randomized = np.sort(scipy.linalg.svdvals(shuffled) ** 2)
    count, sigma, _, low, upper, scale = fitter.mp_fit(
        randomized, n, m, 1, "FC1", 1, 1, False, False, "",
        "darkorchid", 0.55, True, original, randomize=False,
    )
    if not np.isfinite([sigma, low, upper, scale]).all() or sigma <= 0 or scale <= 0:
        raise ValueError("invalid MP fit")
    scaled_upper = (sigma * (1 + 1 / np.sqrt(q))) ** 2
    tw = scaled_upper ** (2 / 3) * m ** (-2 / 3) / np.sqrt(q)
    cutoff = (scaled_upper + np.sqrt(tw)) / scale ** 2
    assert int(count) == int(np.sum(randomized > cutoff))
    row = dict(screen_status="ok", screen_traps=int(count),
               rand_lambda_max=float(randomized[-1] / n),
               mp_edge=float(upper / n), mp_tw_edge=float(cutoff / n),
               rand_max_over_tw=float(randomized[-1] / cutoff),
               rand_mean=float(w.mean()), weight_std=float(w.std()))
    return row, original / n, randomized / n


class Observer(tf.keras.callbacks.Callback):
    def __init__(self, out, screen_seed, minutes):
        super().__init__()
        self.out = out
        self.screen_seed = screen_seed
        self.deadline = monotonic() + 60 * minutes
        self.fitter = ww.WeightWatcher()
        self.rows = []
        self.spectra = {}
        self.checkpoints = {}
        self.last_finite = None
        self.first_positive = None
        self.last_epoch = 0
        self.reason = "early_stop_or_epoch_cap"

    def capture(self, epoch, weights, logs=None):
        self.last_finite = (epoch, [w.copy() for w in weights])
        self.last_epoch = epoch
        row = {"epoch": epoch, **{k: float(v) for k, v in (logs or {}).items()}}
        try:
            # Keep the screen permutation fixed over time, separate from the
            # two fresh analyzer permutations. It never affects training RNG.
            result, orig, rand = screen_fc1(weights, self.screen_seed, self.fitter)
            row.update(result)
            self.spectra["original_%d" % epoch] = orig
            self.spectra["random_%d" % epoch] = rand
            if epoch > 0 and self.first_positive is None and result["screen_traps"] > 0:
                self.first_positive = epoch
                self.save_checkpoint("first_positive", epoch, weights)
        except Exception as exc:
            row.update(screen_status="error", screen_error=repr(exc))
            print("SCREEN_ERROR", epoch, repr(exc), flush=True)
        self.rows.append(row)
        pd.DataFrame(self.rows).to_csv(self.out / "trajectory.csv", index=False)
        # Preserve incremental results even if the job hits a wall-time limit.
        np.savez_compressed(self.out / "fc1_esds.npz", **self.spectra)
        print("TRAJECTORY", json.dumps(row, default=str), flush=True)

    def save_checkpoint(self, role, epoch, weights):
        self.checkpoints[role] = (epoch, [w.copy() for w in weights])
        np.savez_compressed(self.out / (role + "_weights.npz"),
                            **{f"w{i}": w for i, w in enumerate(weights)})

    def on_train_begin(self, logs=None):
        weights = self.model.get_weights()
        self.save_checkpoint("initial", 0, weights)
        self.capture(0, weights)

    def on_epoch_end(self, epoch, logs=None):
        weights = self.model.get_weights()
        if not all(np.isfinite(w).all() for w in weights) or not np.isfinite(logs["loss"]):
            self.reason = "nonfinite_training"
            self.model.stop_training = True
            return
        self.capture(epoch + 1, weights, logs)
        if monotonic() >= self.deadline:
            self.reason = "walltime_cap"
            self.model.stop_training = True


def checkpoint_plot(out, observer, role, epoch):
    original = observer.spectra.get("original_%d" % epoch)
    randomized = observer.spectra.get("random_%d" % epoch)
    if original is None or randomized is None:
        return
    r = next(row for row in observer.rows if row["epoch"] == epoch)
    values = np.r_[original[original > 0], randomized[randomized > 0]]
    bins = np.geomspace(values.min(), values.max() * 1.001, 55)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(original[original > 0], bins=bins, histtype="step", lw=1.6,
            label="Original", color="seagreen")
    ax.hist(randomized[randomized > 0], bins=bins, histtype="step", lw=1.6,
            label="Shuffled", color="firebrick")
    ax.axvline(r["mp_edge"], ls=":", color="grey", label="MP edge")
    ax.axvline(r["mp_tw_edge"], ls="--", color="black", label="MP/TW cutoff")
    ax.set(xscale="log", xlabel="Eigenvalue of WᵀW / N", ylabel="Count",
           title=f"FC1 • {role}, epoch {epoch} • {r['screen_traps']} screen traps")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / (role + "_FC1_esd.png"), dpi=160)
    plt.close(fig)


def analyze_checkpoint(out, observer, role, epoch, weights, seed):
    """Call the actual new public API once for all three layers."""
    model = mirror(weights)
    watcher = ww.WeightWatcher(model=model)
    desc = watcher.describe()
    desc = desc.sort_values("layer_id")
    assert len(desc) == 3, desc
    expected = [(min(a, b), max(a, b)) for a, b in DIMS]
    assert list(zip(desc.M.astype(int), desc.N.astype(int))) == expected, desc
    ids = desc.layer_id.astype(int).tolist()
    labels = dict(zip(ids, LAYER_NAMES))
    summary, matches = watcher.analyze_trap_robustness(
        layers=ids, n_permutations=2, overlap_threshold=0.9,
        seed=seed, return_matches=True, svd_method="accurate",
    )
    assert len(summary) == 3
    assert set(summary.layer_id) == set(ids)
    assert (summary.run_1 == 1).all() and (summary.run_2 == 2).all()
    for frame, suffix in ((summary, "robustness"), (matches, "matches")):
        frame.insert(0, "checkpoint", role)
        frame.insert(1, "epoch", epoch)
        frame.insert(2, "layer", frame.layer_id.map(labels))
        frame.to_csv(out / (role + "_" + suffix + ".csv"), index=False)
    print("ROBUSTNESS", role, summary.to_string(index=False), flush=True)
    # The standard WW MLE is recorded separately, not used as trap evidence.
    alpha = watcher.analyze(layers=ids, plot=False, randomize=False,
                            traps=False, svd_method="accurate")
    alpha.insert(0, "checkpoint", role)
    alpha.insert(1, "epoch", epoch)
    alpha.insert(2, "layer", alpha.layer_id.map(labels))
    alpha.to_csv(out / (role + "_alpha.csv"), index=False)
    checkpoint_plot(out, observer, role, epoch)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True, choices=[0.16, 0.32])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--minutes", type=int, default=100)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    logging.getLogger("weightwatcher").setLevel(logging.WARNING)
    torch.set_num_threads(2)
    assert not torch.cuda.is_available()
    assert not tf.config.list_physical_devices("GPU")
    assert hasattr(ww.WeightWatcher, "analyze_trap_robustness")
    model = build_model(args.seed, args.lr)
    config = dict(seed=args.seed, lr=args.lr, batch_size=32, epochs_cap=args.epochs,
                  minutes_cap=args.minutes, early_stop_delta=1e-4, patience=3,
                  optimizer="SGD", momentum=0, loss_reduction="mean",
                  training_examples=54000, validation_examples=6000,
                  test_examples=10000, dataset="MNIST", init_sha256=digest(model.get_weights()),
                  analyzer_commit=WW_COMMIT, analyzer_version=ww.__version__,
                  tensorflow=tf.__version__, torch=torch.__version__,
                  notebook=NOTEBOOK, screen_seed=10000 + args.seed,
                  robustness_seed=20000 + args.seed, n_permutations=2,
                  overlap_threshold=0.9)
    write_json(out / "config.json", config)
    (x, y), (xt, yt) = tf.keras.datasets.mnist.load_data()
    x = x.astype(np.float32) / 255.0
    xt = xt.astype(np.float32) / 255.0
    observer = Observer(out, config["screen_seed"], args.minutes)
    stopper = tf.keras.callbacks.EarlyStopping(
        monitor="loss", patience=3, min_delta=1e-4, restore_best_weights=True)
    model.fit(x, y, epochs=args.epochs, batch_size=32, validation_split=0.1,
              shuffle=True, verbose=2, callbacks=[observer, stopper])
    # Observer ran BEFORE EarlyStopping, preserving the actual last epoch.
    observer.save_checkpoint("final", *observer.last_finite)
    if stopper.best_weights is not None:
        observer.save_checkpoint("best", int(stopper.best_epoch) + 1,
                                 stopper.best_weights)
    else:
        observer.save_checkpoint("best", *observer.checkpoints["initial"])
    if observer.reason == "early_stop_or_epoch_cap":
        observer.reason = "early_stopped" if stopper.stopped_epoch > 0 else "epoch_cap"
    write_json(out / "training_status.json",
               dict(reason=observer.reason, last_finite_epoch=observer.last_epoch,
                    first_positive_epoch=observer.first_positive,
                    checkpoints={k: ep for k, (ep, _) in observer.checkpoints.items()}))

    metrics = []
    failures = []
    # Only select checkpoints based on training loss or the predeclared screen.
    # Test labels never participate in checkpoint or hyperparameter selection.
    for role, (epoch, weights) in observer.checkpoints.items():
        model.set_weights(weights)
        row = dict(checkpoint=role, epoch=epoch, weight_sha256=digest(weights))
        for split, xx, yy in (("train", x[:54000], y[:54000]),
                              ("validation", x[54000:], y[54000:]),
                              ("test", xt, yt)):
            score = model.evaluate(xx, yy, batch_size=1024, verbose=0, return_dict=True)
            row.update({split + "_" + k: float(v) for k, v in score.items()})
        metrics.append(row)
        pd.DataFrame(metrics).to_csv(out / "checkpoint_metrics.csv", index=False)
        try:
            analyze_checkpoint(out, observer, role, epoch, weights, config["robustness_seed"])
        except Exception as exc:
            import traceback
            traceback.print_exc()
            failures.append(dict(checkpoint=role, error=repr(exc)))
    t = pd.DataFrame(observer.rows)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if "screen_traps" in t:
        ax.plot(t.epoch, t.screen_traps, marker=".", label="FC1 screen traps")
    ax.set(xlabel="Epoch", ylabel="Trap count")
    other = ax.twinx()
    for col in ("accuracy", "val_accuracy"):
        if col in t:
            other.plot(t.epoch, t[col], label=col, ls="--")
    other.set_ylabel("Accuracy")
    lines = ax.get_lines() + other.get_lines()
    if lines:
        ax.legend(lines, [line.get_label() for line in lines], loc="best")
    fig.tight_layout()
    fig.savefig(out / "training_trajectory.png", dpi=160)
    plt.close(fig)
    write_json(out / "analysis_status.json", dict(failures=failures))
    if failures:
        raise RuntimeError(f"Checkpoint analysis failures: {failures}")


if __name__ == "__main__":
    main()
