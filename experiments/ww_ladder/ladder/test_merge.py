"""Test merging and auditing an exact subset of the pinned plan, offline."""
import csv
import gzip
import json
import math
from pathlib import Path
import tempfile
import unittest

from ladder.merge import merge, PROBES, _roles
from ladder.plan import plan, describe


class MergeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "merged"
        self.shard = "pythia-14m-final"
        self.tables = self.root / self.shard
        self.tables.mkdir()
        self.jobs = {self.shard:plan()[self.shard]}
        info = describe(self.jobs[self.shard][0])
        self.rows=[]
        for i, (kind,block,role) in enumerate(sorted(_roles(info),key=str)):
            for tag in ("mle","slope_mp"):
                self.rows.append(dict(info, matrix_id=i, matrix=f"m{i}", kind=kind, block=block,
                                      role=role, estimator=tag, analysis_complete=True, fit_ok=True,
                                      alpha=2.5, erg_ok=True, ERG_gap=1, num_traps=1))
        self.rows[-1].update(fit_ok=False, alpha=-1, erg_ok=False, ERG_gap=None, last_column=37)
        ppl = dict(nll=3.0,nll_sum=3.0*16384,ppl=math.exp(3.0),tokens=16384,correct=43)
        self.record=dict(info, complete=True, pair_count=44,matrix_count=44,
                         ppl={k:dict(ppl) for k in PROBES})

    def execute(self):
        (self.tables/"checkpoints.jsonl").write_text(json.dumps(self.record)+"\n")
        with gzip.open(self.tables/"rows.jsonl.gz","wt") as out:
            for row in self.rows:
                print(json.dumps(row),file=out)
        return merge(self.jobs,self.root,self.dest)

    def test_no_fit_keeps_pair_and_omits_invalid_value(self):
        summary=self.execute()
        self.assertTrue(summary["complete"])
        self.assertEqual(summary["verified_pairs"],44)
        self.assertEqual(summary["invalid_estimate_rows"],1)
        with (self.dest/"checkpoints.csv").open() as f:
            row=next(csv.DictReader(f))
        self.assertEqual(row["raw_traps"],"26")
        self.assertEqual(row["derived_traps"],"18")
        self.assertEqual(row["raw_slope_mp_mean_alpha"],"2.5")
        self.assertEqual(row["raw_slope_mp_valid_fits"],"25")
        with gzip.open(self.dest/"all-metrics.csv.gz","rt") as f:
            records=list(csv.DictReader(f))
        self.assertEqual(len(records),88)
        self.assertEqual(records[-1]["last_column"],"37")

    def test_missing_duplicate_and_probe_integrity(self):
        self.rows[0]=dict(self.rows[1])
        self.record["ppl"]["wikitext_test"]["ppl"]=1
        summary=self.execute()
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["verified_pairs"],43)
        self.assertEqual(summary["valid_probes"],3)
        self.assertEqual(json.loads((self.dest/"replay.json").read_text()),[self.shard])

    def test_missing_shard(self):
        summary=merge(self.jobs,self.root,self.dest)
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["verified_pairs"],0)
        with (self.dest/"checkpoints.csv").open() as f:
            row=next(csv.DictReader(f))
        self.assertEqual(row["raw_traps"],"")
        self.assertEqual(row["derived_traps"],"")
