"""Configure the frozen sim and real scripts for the merged, single-start AD benchmark."""
from pathlib import Path
import shutil
import sys

from pin_replay import REPO


def edit(path, replacements):
    s = path.read_text()
    for left, right in replacements:
        assert s.count(left) == 1, (path, left)
        s = s.replace(left, right)
    compile(s, str(path), "exec")
    path.write_text(s)


def main(panel):
    assert panel in ("sim", "real")
    root = REPO / panel
    shutil.copyfile(Path(__file__).with_name("ad_start.py"), root / "ad_start.py")
    if panel == "sim":
        edit(root / "run.py", [
            ("from inputs import design, make", "from inputs import design, make\nfrom ad_start import fit_ad"),
            ('ss.fit_silverstein(x,shape,backend="cpu")', 'fit_ad(x,shape)'),
            ('"cdf_ks","cdf_rmse","objective","converged"', '''"cdf_ks","cdf_rmse","objective","converged","init_clipped",
                          "grid_ad","grid_null_ad","grid_null_model","grid_candidates",
                          "grid_scale","grid_onset","grid_k","grid_preferred"'''),
            ('raw["init_source"]!="sharp_mp"', 'raw["init_source"]!="full_ad"'),
            ('Unexpected Silverstein default', 'Unexpected full AD initializer'),
            ('''    slope=results[2]
    silver=results[3]
    if silver["status"]=="ok" and silver.get("excluded_modes")==0:
        if not np.isclose(slope["alpha"],silver["init_raw"],rtol=1e-8,atol=1e-10):
            raise RuntimeError(f"Silverstein seed mismatch for {key}")''',
             '''    silver=results[3]
    if silver["status"]!="error":
        assert silver["init_source"]=="full_ad" and silver["grid_candidates"]==13300
        assert silver["n_starts"]==1'''),
            ('jobs=jobs[args.shard::args.shards]', '''# Keep the exact original IDs and seeds. Group by aspect to amortize
    # the dense CDF calculation. Linux workers inherit read-only banks.
    jobs.sort(key=lambda k:k[1]/k[2])
    jobs=jobs[len(jobs)*args.shard//args.shards:len(jobs)*(args.shard+1)//args.shards]
    for q in sorted({k[1]/k[2] for k in jobs}):
        print("Building AD bank", q, flush=True)
        ss._ad_bank(q)'''),
        ])
        return
    edit(root / "replay093.py", [
        ('import weightwatcher\n', 'import weightwatcher\nfrom ad_start import fit_ad\n'),
        ('ss.fit_silverstein(y, shape, backend="cpu")', 'fit_ad(y, shape)'),
        ('r["init_source"] == "sharp_mp"', 'r["init_source"] == "full_ad"'),
        ('assert np.isclose(rows["Silverstein"]["init_raw"], rows["Slope_MP"]["alpha"])',
         'assert rows["Silverstein"]["grid_candidates"] == 13300 and rows["Silverstein"]["n_starts"] == 1'),
        ('"n_valid_starts"):', '"n_valid_starts","init_source","grid_ad","grid_null_ad","grid_k","grid_onset","grid_candidates"):'),
    ])
    edit(root / "summarize093.py", [
        ('    assert np.allclose(stage["alpha"]["Slope_MP"],stage["init_raw"]["Silverstein"],atol=1e-10,rtol=1e-8)',
         '''    seeds = f[f.method.eq("Silverstein") & f.grid_candidates.notna()].copy()
    assert len(seeds) >= len(ok[ok.method.eq("Silverstein")]) > 0
    assert seeds.init_source.eq("full_ad").all() and seeds.grid_candidates.eq(13300).all()
    assert seeds.n_starts.eq(1).all() and seeds.init_raw.eq(seeds.alpha_center).all()
    assert ok[ok.method.eq("Silverstein")].grid_candidates.eq(13300).all()
    save(seeds[KEY+["status","spectrum_sha256","init_source","init_raw","grid_ad","grid_null_ad",
                    "grid_null_model","grid_k","grid_onset","alpha","k","onset"]],"initializer_check")'''),
        ('    d=d[d.kind.isin(["K","Q"])]', '''    sil = d[d.method.eq("Silverstein") & d.valid]
    assert len(sil) and sil.init_source.eq("full_ad").all() and sil.grid_candidates.eq(13300).all()
    d=d[d.kind.isin(["K","Q"])]'''),
    ])
    # The legacy rank-sweep helpers also call the original CPU module directly.
    edit(Path("experiments/estimator_paper_cpu/run.py"), [
        ('fit_silverstein(x,shape,omit_top=omit,backend="cpu")',
         'fit_silverstein(x,shape,omit_top=omit,backend="cpu",init="full_ad")'),
    ])


if __name__ == "__main__":
    main(sys.argv[1])
