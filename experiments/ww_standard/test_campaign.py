import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
import pandas as pd
import campaign as c
import measure


class Fixture(torch.nn.Module):
    config = type("Config", (), {"vocab_size": 16, "num_hidden_layers": 1})()

    def forward(self, input_ids, use_cache):
        return type("Output", (), {"logits": torch.zeros(*input_ids.shape, 16)})()


class Tokenizer:
    def encode(self, text, **kwargs):
        return [int(text)] * 33000


def fake_load(r, tmp):
    r.update(architecture="gpt2", weights_sha256=str(r["step"]), tokenizer_sha256="fixture")
    torch.manual_seed(42)
    w = torch.randn(96, 96)
    w[:16] *= torch.arange(16, 0, -1).float().sqrt()[:, None]
    model = Fixture()
    roles = ("K","Q","V","O","up","down")
    for role in roles:
        setattr(model, role, torch.nn.Parameter(w.clone()))
    model.embedding = torch.nn.Embedding.from_pretrained(w)
    model.lm_head = torch.nn.Linear(96, 96, bias=False)
    model.lm_head.weight = model.embedding.weight
    return model, Tokenizer(), lambda m: [(0, role, getattr(m, role)) for role in roles]


class Checks(unittest.TestCase):
    def test_plan(self):
        rows, conf = c.plan("example")
        self.assertEqual(len(rows), 8)
        with patch("campaign.csv.DictReader", return_value=rows[:5]):
            c.plan("example")
        with patch("campaign.csv.DictReader", return_value=rows[:4]):
            with self.assertRaises(ValueError):
                c.plan("example")
        pair = [rows[0], dict(rows[1], model="larger", nominal_M="64")]
        with patch("campaign.csv.DictReader", return_value=pair), patch("campaign.json.loads", return_value=dict(conf, design="ladder")):
            c.plan("example")
        for spec in [None, {}, dict(conf["splits"]["test"], revision="main")]:
            with patch("campaign.json.loads", return_value=dict(conf, splits={"test":spec})):
                with self.assertRaisesRegex(ValueError, "pinned test"):
                    c.plan("example")

    def test_collection(self):
        rows, conf = c.plan("example")
        spec = conf["splits"]["test"]
        conf["splits"] = {key: dict(spec, file=str(i)) for i,key in enumerate(c.SPLITS, 1)}
        with tempfile.TemporaryDirectory() as d, patch("measure.load", fake_load), patch("campaign.split_text", lambda spec, folder: spec["file"]):
            root = Path(d)
            with patch("campaign.collect", side_effect=ValueError("bad checkpoint")):
                c.worker(rows[0], conf, 0, root)
            c.worker(rows[1], conf, 1, root)
            result = c.summarize(rows[:3], root)
            self.assertEqual(result.status.iloc[0], "failed")
            self.assertEqual(result.preflight.iloc[1], "passed")
            self.assertEqual(result.status.iloc[2], "failed")
            for s in c.SPLITS:
                self.assertAlmostEqual(result[s + "_ppl"].iloc[1], 16, places=4)
            df = pd.read_parquet(root / "metrics.parquet")
            self.assertEqual(len(df), 14)
            self.assertEqual(set(df.ww_svd_method), {"fast"})
            self.assertEqual(set(df.ww_svd_backend), {"cpu"})
            record = json.loads((root/"1"/"record.json").read_text())
            self.assertEqual(c.check_inventory(record["checkpoint"], df), 7)
            for bad in (df.iloc[1:], df[df.ww_role != "token_embedding"],
                        pd.concat([df, df.iloc[:1]])):
                with self.assertRaisesRegex(ValueError, "matrix/estimator"):
                    c.check_inventory(record["checkpoint"], bad)
            self.assertTrue({"alpha","num_traps","ERG_gap","D","xmin"} <= set(df))
            for label in c.EST:
                self.assertEqual(df.loc[df.ww_estimator == label, "num_traps"].count(), 7)

    def test_skips_have_no_weightwatcher_or_svd(self):
        rows, conf = c.plan("example")
        model = Fixture()
        def forbidden(_):
            self.fail("Attempted to extract projections")
        with tempfile.TemporaryDirectory() as d, patch("measure.load") as load, \
                patch("campaign.cached_text", return_value="1"), \
                patch("campaign.analyze_matrices") as analyze, patch("torch.linalg.svdvals") as svd:
            root = Path(d)
            load.side_effect = [FileNotFoundError("missing weights"), (model, None, forbidden),
                                (model, Tokenizer(), forbidden)]
            with patch("measure.evaluate", side_effect=ValueError("forward failed")) as evaluate:
                for i in range(3):
                    c.worker(rows[i], conf, i, root)
                evaluate.assert_called_once()
            analyze.assert_not_called()
            svd.assert_not_called()
            result = c.summarize(rows[:3], root)
            self.assertEqual(result.status.tolist(), ["skipped"] * 3)
            self.assertEqual(result.rows.sum(), 0)
            for reason, needle in zip(result.reason, ["missing weights", "tokenizer", "forward failed"]):
                self.assertIn(needle, reason)
                self.assertNotIn("metrics.parquet", reason)
            self.assertFalse(list(root.rglob("*.parquet")))

    def test_malformed_scores_block_analysis(self):
        rows, conf = c.plan("example")
        good = measure.evaluate(Fixture(), Tokenizer(), dict(rows[0], architecture="gpt2"), "2")
        c.check_score(good, rows[0]["context"])
        bad = [dict(targets=0), dict(ppl=float("inf")), dict(loss=float("nan")),
               dict(ppl=17.0), dict(nll=good["nll"][:-1]), dict(labels_sha=""),
               dict(nll=[float("nan")] + good["nll"][1:]),
               dict(window_starts=[0] * len(good["nll"]))]
        with tempfile.TemporaryDirectory() as d, patch("measure.load", fake_load), \
                patch("campaign.cached_text", return_value="2"), patch("campaign.analyze_matrices") as analyze:
            for i, change in enumerate(bad):
                with self.subTest(change=change), patch("measure.evaluate", return_value=dict(good, **change)):
                    c.worker(dict(rows[0]), conf, i, Path(d))
                    record = json.loads((Path(d)/str(i)/"record.json").read_text())
                    self.assertEqual(record["preflight"], "skipped")
                    self.assertEqual(record["scores"], {})
            analyze.assert_not_called()

    def test_real_test_score_once_before_analysis_even_without_training_split(self):
        rows, conf = c.plan("example")
        order = []
        original = measure.evaluate
        def evaluate(model, tok, row, text):
            order.append(text)
            if text == "validation":
                raise ValueError("optional split failed")
            return original(model, tok, row, "1")
        def failure(*args):
            order.append("analysis")
            raise RuntimeError("matrix failure after scoring")
        def text(frozen):
            file = json.loads(frozen)["file"]
            return "validation" if "validation" in file else "test"
        with tempfile.TemporaryDirectory() as d, patch("measure.load", fake_load), \
                patch("campaign.cached_text", text), patch("campaign.analyze_matrices", failure), \
                patch("measure.evaluate", evaluate):
            c.worker(rows[0], conf, 0, Path(d))
            self.assertEqual(order, ["test", "validation", "analysis"])
            rec = json.loads((Path(d)/"0/record.json").read_text())
            self.assertEqual(rec["preflight"], "passed")
            self.assertAlmostEqual(rec["scores"]["test"]["ppl"], 16, places=4)
            self.assertEqual(len(rec["issues"]), 2)

    def test_resume_scores_match_prior_weight_digest_and_never_refit(self):
        rows, conf = c.plan("example")
        conf["splits"]["validation"] = None
        actual = "a" * 64
        def known(row, tmp):
            model, tok, proj = fake_load(row, tmp)
            row["weights_sha256"] = actual
            return model, tok, proj
        with tempfile.TemporaryDirectory() as d, patch("measure.load", known), \
                patch("campaign.cached_text", return_value="1"), patch("campaign.analyze_matrices") as analyze:
            for i, expected in enumerate([actual, "b" * 64]):
                rows[i].update(reuse_from="1234-1/" + str(i), expected_lfs=expected)
                c.worker(rows[i], conf, i, Path(d))
            result = c.summarize(rows[:2], Path(d))
            self.assertEqual(result.status.tolist(), ["reused", "skipped"])
            self.assertEqual(result.reuse_from.iloc[0], "1234-1/0")
            self.assertAlmostEqual(result.test_ppl.iloc[0], 16, places=4)
            self.assertIn("digest differs", result.reason.iloc[1])
            analyze.assert_not_called()
