"""Unit and actual WeightWatcher 0.9.1 integration tests."""
from pathlib import Path
import csv
import os
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np
import torch
import replay as r


class ReplayTests(unittest.TestCase):
    def test_rank_error(self):
        x=r.validate_esd([1,4,9],(3,7))
        self.assertAlmostEqual(r.rank_energy(x,2)[0],13/14)
        self.assertAlmostEqual(r.rank_energy(x,2)[1],np.sqrt(1/14))
        self.assertEqual(r.rank_energy(x,0),(None,None))
        with self.assertRaises(ValueError):
            r.validate_esd(x,(4,7))
        with self.assertRaises(ValueError):
            r.validate_esd([1,-1,4],(3,7))

    def test_coverage_and_archive(self):
        self.assertEqual(len(r.NAMES),42)
        opts=SimpleNamespace(vectors=False,traps=False)
        x,frame,native,source=r.matrix_data(None,{"eigenvalues":[1,2,3]},(3,5),opts)
        np.testing.assert_array_equal(x,[1,2,3])
        self.assertIsNone(frame)
        self.assertEqual(source,"archived_exact_esd")
        self.assertEqual(r.matrix_data(None,None,(3,5),opts)[3],"unavailable")

    def test_matrix_vector_orientation_and_entropy(self):
        rng=np.random.default_rng(42)
        w=torch.tensor(rng.normal(size=(32,64)),dtype=torch.float64)
        opts=SimpleNamespace(vectors=True,traps=False)
        x,frame,_,_=r.matrix_data(w,None,(32,64),opts)
        np.testing.assert_allclose(x,np.linalg.svd(w.numpy(),compute_uv=False)[::-1]**2,# WW framework extraction may round weights to float32.
                                   rtol=1e-6,atol=1e-10)
        row=dict(status="success",xmin=x[16])
        metrics=r.vector_metrics(frame,row,.95,64)
        self.assertEqual(metrics["tail_vector_modes"],16)
        self.assertEqual(metrics["bulk_vector_modes"],16)
        for side in ("u","v"):
            self.assertTrue(0 <= metrics[f"all_{side}_high_entropy_pct"] <= 100)
            self.assertEqual(metrics[f"{side}_entropy_threshold"],r.entropy_threshold(metrics[f"{side}_length"],.95,64))

    def test_real_ww_slope_and_erg(self):
        from weightwatcher.WW_sharp_mp import mp_table
        z,F=mp_table(.5)
        bulk=np.interp((np.arange(48)+.5)/48,F,z)
        tail=.9*(1-(np.arange(16)+.5)/16)**(-1/(2.3-1))
        x=np.sort(np.r_[bulk,tail])
        for omit in (0,1):
            row=r.fit_spectrum(x,(64,128),"sharp_mp","cpu",omit)
            self.assertEqual(row["status"],"success",row)
            self.assertEqual(row["pl_backend_used"],"cpu")
            self.assertEqual(row["candidate_retained_rank"],row["num_pl_spikes"]+omit)
            self.assertIn("ERG_gap_old",row)
            self.assertIn("ERG_gap_new",row)
        row=r.fit_spectrum(x,(64,128),"ww","cpu",0)
        self.assertEqual(row["status"],"success",row)
        self.assertEqual(row["D_kind"],"conditional_tail_ks")

    def test_real_ww_silverstein_and_erg(self):
        from weightwatcher.WW_silverstein import _population, silverstein_cdf
        tau,weights=_population(np.array([2.4,.3,0.,np.log(1.5)]),np)
        z,F=silverstein_cdf(tau,weights,.5)
        x=np.interp((np.arange(128)+.5)/128,F,z)
        row=r.fit_spectrum(x,(128,256),"silverstein","cpu",0)
        self.assertEqual(row["status"],"success",row)
        self.assertEqual(row["alpha_kind"],"population_covariance")
        self.assertEqual(row["D_kind"],"full_esd_ks")
        self.assertEqual(row["pl_backend_used"],"cpu")
        self.assertIn("ERG_gap_new_empirical_cutoff",row)
        self.assertLess(abs(row["alpha"]-2.4),.6)

    def test_native_trap_metrics(self):
        rng=np.random.default_rng(17)
        w=torch.tensor(rng.standard_normal((32,64)),dtype=torch.float32)
        opts=SimpleNamespace(vectors=False,traps=True)
        x,_,native,source=r.matrix_data(w,None,(32,64),opts)
        self.assertEqual(source,"checkpoint_weight")
        self.assertEqual(native.get("native_metrics_status"),"ok",native)
        self.assertIn("native_num_traps",native)

    def test_saved_checkpoint_archive_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            disk=Path(tmp)
            full=disk/"source"; full.mkdir()
            (full/"spectral_records").mkdir()
            state={k:torch.ones(4,6) for k in r.NAMES.values()}
            state["embed.weight"]=torch.ones(8,4)
            state["final_norm.weight"]=torch.ones(4)
            m=dict(step=10,validation_ppl=23.,training_ppl=21.,test_ppl=24.)
            cp=full/"step-00000010.pt"
            torch.save(dict(model=state,metrics=m),cp)
            r.atomic(full/"metrics-00000010.json",m)
            ar=dict(summary=dict(step=20,validation_ppl=22.),layers=[],
                    exact_spectra={k:dict(shape=[4,6],eigenvalues=[1,2,3,4]) for k in r.NAMES})
            r.atomic(full/"spectral_records"/"step-00000020.json",ar)
            args=r.parser().parse_args(["--disk",str(disk),"--full-run",str(full),
                       "--out",str(disk/"output"),"--no-vectors","--no-traps"])
            args.depth_run=disk/"depth"
            args.out=disk/"output"
            r.run(args)
            with (args.out/"layers.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),2*43*3)
            self.assertEqual(sum(x["status"]=="unavailable" for x in rows),3)
            self.assertEqual(r.read(args.out/"best.json")[0]["best_saved"],[23.,10])
            self.assertEqual(r.read(args.out/"best.json")[0]["best_recorded"],[22.,20])
            receipt=args.out/"records/full/step-00000010/complete.json"
            timestamp=receipt.stat().st_mtime_ns
            r.run(args)
            self.assertEqual(receipt.stat().st_mtime_ns,timestamp)

    def test_requested_native_backend(self):
        backend=os.environ.get("WW091_TEST_BACKEND","cpu")
        if backend=="cpu":
            return
        from weightwatcher.WW_sharp_mp import mp_table
        from weightwatcher.WW_silverstein import _population, silverstein_cdf
        z,F=mp_table(.5)
        bulk=np.interp((np.arange(48)+.5)/48,F,z)
        tail=.9*(1-(np.arange(16)+.5)/16)**(-1/(2.3-1))
        x=np.sort(np.r_[bulk,tail])
        tau,weights=_population(np.array([2.4,.3,0.,np.log(1.5)]),np)
        z,F=silverstein_cdf(tau,weights,.5)
        y=np.interp((np.arange(128)+.5)/128,F,z)
        for method,esd,shape,tol in (("sharp_mp",x,(64,128),.08),
                                     ("silverstein",y,(128,256),.25)):
            cpu=r.fit_spectrum(esd,shape,method,"cpu",0)
            native=r.fit_spectrum(esd,shape,method,backend,0)
            self.assertEqual(cpu["status"],"success",cpu)
            self.assertEqual(native["status"],"success",native)
            self.assertEqual(native["pl_backend_used"],backend)
            self.assertLess(abs(cpu["alpha"]-native["alpha"]),tol)

    def test_failed_fits_not_averaged(self):
        rows=[dict(method="ww",role="Q",status="success",alpha=2.,tail_fraction=.2,native_confidence_weight=1.),
              dict(method="ww",role="Q",status="failed",alpha=-1)]
        s=next(x for x in r.summarize(rows,{},"full",10) if x["method"]=="ww" and x["group"]=="qk")
        self.assertEqual(s["alpha_mean"],2.)
        self.assertEqual(s["expected"],2)
        self.assertEqual(s["valid"],1)


if __name__=="__main__":
    unittest.main()
