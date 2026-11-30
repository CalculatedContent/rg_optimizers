"""Append known upper modes to archived spectra; compare fits to the untouched raw estimate."""
import argparse
import io
import logging
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from weightwatcher.RMT_Util import fit_clipped_powerlaw
from weightwatcher.constants import EVALS_THRESH, WW_POWERLAW_PACKAGE


def fit(values):
    used = np.sort(values[values > EVALS_THRESH])
    clipped, _, raw = fit_clipped_powerlaw(
        used, max_fingers=7, min_alpha=2., finger_thresh=1., plot=False,
        logger=logging.getLogger("planted"), pl_package=WW_POWERLAW_PACKAGE)
    return raw.alpha, clipped.alpha, len(used) - clipped.N


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Trajectory folder with layer_fits.csv and spectra.zip")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fits = pd.read_csv(args.source/"layer_fits.csv")
    fits = fits[fits.step.eq(fits.arm.map({"sgdm":33000, "native":20000, "modified":20000}))]
    records = []
    with ZipFile(args.source/"spectra.zip") as bundle:
        for (arm, seed, step), grp in fits.groupby(["arm","seed","step"]):
            with np.load(io.BytesIO(bundle.read(f"spectra/{arm}_{seed}_{step}.npz"))) as spectra:
                for layer, phases in grp.groupby("layer"):
                    base = spectra[layer]
                    ref = phases.set_index("mode")
                    original, original_strict, removed = fit(base)
                    np.testing.assert_allclose([original, original_strict], ref.loc[["off","strict_six"], "alpha"], rtol=1e-9)
                    assert removed == ref.loc["strict_six","actual_removed"]
                    for count in (1,2):
                        for gap in (2.,5.,10.):
                            spikes = base.max() * gap * (1.05 ** np.arange(count))
                            y = np.concatenate([base, spikes])
                            assert max(base) < min(spikes)
                            raw, clipped, n_removed = fit(y)
                            if n_removed == count:
                                np.testing.assert_allclose(clipped, original, rtol=1e-11)
                            raw_error, clipped_error = abs(raw-original), abs(clipped-original)
                            records.append(dict(arm=arm, seed=seed, step=step, layer=layer, planted=count,
                                min_gap_ratio=gap, raw_original=original, original_removed=removed,
                                raw_injected=raw, strict_injected=clipped, removed=n_removed,
                                exact_support=(count == n_removed), raw_abs_error=raw_error,
                                strict_abs_error=clipped_error, closer=clipped_error<raw_error-1e-10,
                                farther=clipped_error>raw_error+1e-10))
    data = pd.DataFrame(records)
    args.output.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output/"planted_mode_fits.csv", index=False, float_format="%.10g")
    summary = data.groupby(["arm","planted","min_gap_ratio"]).agg(
        n=("seed","size"), unchanged=("removed",lambda n:(n==0).sum()), exact=("exact_support","sum"),
        restored_more_closely=("closer","sum"), restored_less_closely=("farther","sum"),
        mean_raw_error=("raw_abs_error","mean"), mean_strict_error=("strict_abs_error","mean"))
    summary.to_csv(args.output/"planted_mode_summary.csv",float_format="%.10g")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
