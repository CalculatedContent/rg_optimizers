"""Update the pinned f8de706 experiment harness in the runner checkout only."""
from pathlib import Path
from hashlib import sha256


PIN = "8a82ea0e8c9e46c3f347499b74e16080ef19e474"
PREVIOUS = "13301de90abbefe97aafc47989fe060d699aea3b"


def checked(path, digest):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected bootstrap harness {path}")
    return data.decode()


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old[:64]}")
    return text.replace(old, new)


prepare = checked("prepare.py", "e0a0a27069804ac2248aec7aafae1175d62878581d768aa7d127f4cd34648b15")
runner = checked("runner.py", "e665521c5ec387dba830bc5573c211b174add1d08fdbf20fd6ea03f538906cc8")
prepare = once(prepare, PREVIOUS, PIN)
prepare = once(prepare, "106fac28e9a5cf6445df6493b644f66d0cd6c2e3",
               "d3f1869095d1113961cf95d34598ab5e036eb5d3")
runner = once(runner, PREVIOUS, PIN)
runner = once(runner, 'assert mle._index is not None', '''assert mle._index is not None
from weightwatcher import WW_silverstein as ss413
import ad413_cpu
ad413_cpu.install()
''')
runner = once(runner, '"fit_rank","alpha_at_bound")',
''' "fit_rank","alpha_at_bound","init_clipped","fraction_center","scale_center",
         "onset_ratio_center","grid_ad","grid_null_model","grid_null_ad","grid_candidates")


def record_grid(rec, x, shape):
    """Preserve the original grid result, even for a rejected refinement."""
    assert rec["init_source"] == "full_ad" and rec["n_starts"] == 1
    assert rec["grid_candidates"] == 13300 and rec["grid_null_model"] in ("mp","two_atom")
    assert np.isfinite(rec["grid_ad"]) and np.isfinite(rec["grid_null_ad"])
    raw = tuple(rec[key+"_center"] for key in ss413._SEED_KEYS)
    if rec["init_clipped"]:
        raw, scores = ss413._full_ad_seed(x, len(x)/max(shape))
        assert scores["grid_ad"] == rec["grid_ad"]
    a, f, scale, ratio = raw
    assert a == rec["init_raw"] and 0 < f < 1
    k = int(round(f * len(x)))
    rec.update(grid_alpha=a, grid_fraction=f, grid_scale=scale, grid_onset_ratio=ratio,
               grid_onset=scale*ratio, grid_k=k, grid_xmin=x[-k] if k else np.nan,
               grid_pareto_wins=rec["grid_ad"] < rec["grid_null_ad"])
    return rec
''')
runner = once(runner, 'fit_silverstein(x,shape,backend="cpu")',
             'fit_silverstein(x,shape,backend="cpu",init="full_ad")')
runner = once(runner, 'z["init_source"]=="sharp_mp"', 'z["init_source"]=="full_ad"')
runner = once(runner, 'rec.update({key:z.get(key) for key in BOUND})',
              'rec.update({key:z.get(key) for key in BOUND})\n                record_grid(rec, x, shape)')
runner = once(runner, '''        return dict(rec,status="bound" if d.get("alpha_at_bound") else "no_valid_start",
                   error=str(exc),**{k:v for k,v in d.items() if k in BOUND})''',
              '''        rec.update(status="bound" if d.get("alpha_at_bound") else "no_valid_start",
                   error=str(exc),**{k:v for k,v in d.items() if k in BOUND})
        return record_grid(rec, x, shape)''')
runner = once(runner, '''        # Silverstein runs its initializer on the numerically resolved subspace.
        y=x[x>x[-1]*1.e-12]
        check=sl if len(x)==len(y) else fit_sharp_mp(y,(len(y),shape[1]),backend="cpu")
        assert np.isclose(check["alpha"],ss["init_raw"],rtol=1e-8),r["id"]''',
              '''        assert ss["init_source"] == "full_ad" and ss["grid_candidates"] == 13300
        assert ss["grid_alpha"] == ss["init_raw"] and ss["n_starts"] == 1''')
runner = once(runner, '.init_source=="sharp_mp"', '.init_source=="full_ad"')
runner = once(runner, 'keys=keys[index::OBS_SHARDS]',
              'keys=sorted(keys, key=lambda i: (rows[i]["m"]/rows[i]["n"],i))\n'
              '                keys=keys[len(keys)*index//OBS_SHARDS:len(keys)*(index+1)//OBS_SHARDS]')
runner = once(runner, '''    # Rotate among groups so that large layers are spread over many runners.
    ordered=sorted(rows,key=lambda i:(-rows[i]["m"],i))
    return [ordered[j::SHARDS] for j in range(SHARDS)]''',
              '''    # Balance work and keep adjacent aspect ratios together for CDF reuse.
    # Draw keys depend only on the frozen per-matrix seed, never this partition.
    ordered = sorted(rows, key=lambda i: (rows[i]["m"]/rows[i]["n"], rows[i]["m"], i))
    weights = [0.08 if rows[i]["m"] < 20 else 1. + rows[i]["m"]/900 for i in ordered]
    costs = np.cumsum(weights)
    cuts = [0]
    for j in range(1, SHARDS):
        target = int(np.searchsorted(costs, j * costs[-1] / SHARDS)) + 1
        cuts.append(min(len(rows)-(SHARDS-j), max(cuts[-1]+1, target)))
    cuts.append(len(rows))
    return [ordered[a:b] for a,b in zip(cuts,cuts[1:])]''')
runner = once(runner, '        all_rows=[]', '        all_rows=[]\n        prefix=[]')
runner = once(runner, '            all_rows.append(summary(f,sims))',
              '''            silver = sims[(sims.method=="Silverstein") & (sims.status=="ok")]
            if len(silver):
                assert silver.init_source.eq("full_ad").all() and silver.grid_candidates.eq(13300).all()
                assert silver.n_starts.eq(1).all()
            prefix.append(sims[sims.rep<8].copy())
            all_rows.append(summary(f,sims))''')
runner = once(runner, '        summary_tables(pd.concat(all_rows,ignore_index=True),out)',
              '''        summary_tables(pd.concat(all_rows,ignore_index=True),out)
        csvwrite(out/"prefix413.csv.gz",pd.concat(prefix,ignore_index=True))''')
runner = once(runner, '## 0.9.3 paired bootstrap', '## WW #413 full AD paired bootstrap')
compile(runner, "runner.py", "exec")
Path("prepare.py").write_text(prepare)
Path("runner.py").write_text(runner)
