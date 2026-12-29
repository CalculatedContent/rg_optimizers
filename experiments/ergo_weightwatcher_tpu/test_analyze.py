import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from safetensors.numpy import save_file
import weightwatcher as ww

import analyze


class ShardRunTest(unittest.TestCase):
    def test_default_cli_skips_legacy_results_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "ergo-results" / "ww-ergo-pr403"
            root.mkdir(parents=True)
            old = root / "details.00003.df"
            old.write_bytes(b"attention-only")
            with patch.dict(os.environ, DATA_MOUNT=directory), patch.object(os.path, "ismount", return_value=True), \
                    patch.object(sys, "argv", ["analyze.py"]), patch("weightwatcher.RMT_Util._tpu_device", Mock(type="tpu")), \
                    patch.object(analyze, "inventory", return_value=[]), patch.object(analyze, "process_shards") as full:
                analyze.main()
            self.assertEqual(full.call_args.args[1], root / "full-moe")
            self.assertEqual(old.read_bytes(), b"attention-only")

    def test_ten_projection_benchmark_selects_pairs_and_checkpoints_csv(self):
        names = [f"layers.1.feed_forward.{proj}.expert_{expert:03d}"
                 for proj in ("down_proj", "up_proj") for expert in range(6)]
        description = pd.DataFrame({"name": names, "layer_id": range(8, 20)})
        watcher = Mock()
        watcher.describe.return_value = description
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "benchmark-10"
            csv = output / "details.00003.csv"
            called = []
            interrupted = False
            def analyze_one(*, layers, include_moe_experts, randomize, ERG, svd_method):
                nonlocal interrupted
                self.assertTrue(include_moe_experts and randomize and ERG)
                self.assertEqual(svd_method, "fast")
                if called:
                    self.assertEqual(pd.read_csv(csv).layer_id.tolist(), called)
                if len(called) == 3 and not interrupted:
                    interrupted = True
                    raise InterruptedError
                called.extend(layers)
                return description[description.layer_id.isin(layers)]
            watcher.analyze.side_effect = analyze_one
            with patch.object(analyze, "inventory", return_value=[None, None, {}]), patch.object(analyze, "stage_shard"):
                with self.assertRaises(InterruptedError):
                    analyze.benchmark_moe_shard(Path(directory), output, lambda path: watcher, benchmark="ten")
                self.assertFalse(list(output.glob("*.df")))
                for _ in range(2):
                    analyze.benchmark_moe_shard(Path(directory), output, lambda path: watcher, benchmark="ten")
            self.assertEqual(watcher.describe.call_count, 2)
            watcher.describe.assert_called_with(include_moe_experts=True)
            self.assertEqual(called, [8, 14, 9, 15, 10, 16, 11, 17, 12, 18])
            self.assertEqual(pd.read_csv(csv).layer_id.tolist(), called)
            self.assertEqual([p.name for p in output.iterdir()], [csv.name])

    def test_existing_shard_checkpoints_export_to_csv_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for stem in ("details.00002", "details.00003.partial"):
                frame = pd.DataFrame({"name": ["001", "NA"], "alpha": [2.123456789012345, 3.1]})
                frame.to_pickle(root / f"{stem}.df")
                csv = analyze.restore_csv(root / f"{stem}.csv")
                pd.testing.assert_frame_equal(analyze.read_csv(csv), frame)
                with patch.object(pd, "read_pickle", side_effect=AssertionError("CSV already exists")):
                    analyze.restore_csv(csv)

    def test_moe_benchmark_times_experts_first_and_resumes(self):
        prefix = "layers.1.feed_forward."
        names = ["layers.1.attention.wo", prefix + "up_proj.expert_000",
                 prefix + "up_proj.expert_001", prefix + "down_proj.expert_000"]
        description = pd.DataFrame({"name": names, "layer_id": range(1, 5)})
        watcher = Mock()
        watcher.describe.return_value = description
        calls = []

        def analyze_layer(*, layers, include_moe_experts, randomize, ERG, svd_method):
            self.assertTrue(include_moe_experts and randomize and ERG)
            self.assertEqual(svd_method, "fast")
            layer_id, = layers
            if len(calls) == 1 and not resume:
                raise InterruptedError
            calls.append(layer_id)
            return description[description.layer_id == layer_id]

        watcher.analyze.side_effect = analyze_layer
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "moe-shard-00003"
            with patch.object(analyze, "inventory", return_value=[None, None, {}]), \
                    patch.object(analyze, "stage_shard") as stage:
                resume = False
                with self.assertRaises(InterruptedError):
                    analyze.benchmark_moe_shard(Path(directory), output, lambda path: watcher)
                self.assertTrue((output / "details.00003.partial.csv").exists())
                resume = True
                analyze.benchmark_moe_shard(Path(directory), output, lambda path: watcher)
                analyze.benchmark_moe_shard(Path(directory), output, lambda path: watcher)
            self.assertEqual(stage.call_count, 2)
            self.assertEqual(calls, [2, 4, 1, 3])
            self.assertEqual(pd.read_csv(output / "details.00003.csv").layer_id.tolist(), calls)
            self.assertFalse((output / "details.00003.partial.csv").exists())

    def test_interrupted_run_resumes_and_merges_once_all_shards_finish(self):
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "results"
            output.mkdir()
            names = [
                ["tok_embeddings", "output"],
                ["layers.0.attention.wo", "layers.0.attention.wqkv", "layers.0.feed_forward.down",
                 "layers.0.feed_forward.up"],
                ["layers.1.attention.wo", "layers.1.attention.wqkv"],
            ]
            entries = []
            for number, (filename, layers) in enumerate(zip(analyze.SHARDS, names), 1):
                path = root / filename
                tensors = {n + ".weight": rng.standard_normal((100, 96), dtype=np.float32) for n in layers}
                if number == 3:
                    tensors["layers.1.feed_forward.down_proj"] = rng.standard_normal((2, 100, 96), dtype=np.float32)
                save_file(tensors, str(path))
                entries.append({"rfilename": filename, "size": path.stat().st_size,
                                "lfs": {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}})

            completed = []
            interrupt = True

            class Watcher(ww.WeightWatcher):
                def analyze(self, **kwargs):
                    nonlocal interrupt
                    if interrupt and len(completed) == 4:
                        interrupt = False
                        raise InterruptedError("simulated disconnect and process loss")
                    result = super().analyze(**kwargs)
                    completed.append(result.name.iat[0])
                    return result

            def watcher(path):
                return Watcher(model=str(path))

            # A broken staging link may remain after replacement of a source file.
            stale = output / "staging" / "00002" / analyze.SHARDS[1]
            stale.parent.mkdir(parents=True)
            stale.symlink_to(root / "missing.safetensors")

            with self.assertRaises(InterruptedError):
                analyze.process_shards(root, output, entries, watcher)
            self.assertTrue(pd.read_csv(output / "details.00001.csv").empty)
            self.assertEqual(len(pd.read_csv(output / "details.00002.csv")), 3)
            self.assertEqual(len(pd.read_csv(output / "details.00003.partial.csv")), 1)
            self.assertFalse(list(output.rglob("*.df")))
            self.assertFalse((output / "details.csv").exists())
            first = (output / "first-details.csv").read_bytes()

            analyze.process_shards(root, output, entries, watcher)
            merged = pd.read_csv(output / "details.csv")
            self.assertEqual(merged.name.tolist(), completed)
            self.assertEqual(len(set(completed)), 7)
            self.assertIn("layers.1.feed_forward.down_proj.expert_001", completed)
            self.assertNotIn(analyze.PILOT_EXCLUSION, completed)
            self.assertTrue({"alpha", "ERG_gap", "num_traps", "analysis_seconds"} <= set(merged.columns))
            self.assertTrue((merged.analysis_seconds >= 0).all())
            shard_two = pd.read_csv(output / "details.00002.csv")
            shard_three = pd.read_csv(output / "details.00003.csv")
            self.assertEqual(merged.layer_id[:3].tolist(), shard_two.layer_id.tolist())
            self.assertEqual(merged.layer_id[3:].tolist(),
                             list(range(shard_two.layer_id.max() + 1, shard_two.layer_id.max() + 5)))
            self.assertEqual(merged.source_layer_id[3:].tolist(), shard_three.layer_id.tolist())
            self.assertFalse(list(output.rglob("*.df")))
            self.assertTrue(all((root / e["rfilename"]).is_file() for e in entries))
            self.assertFalse(list((output / "staging").rglob("*.safetensors")))

            analyze.process_shards(root, output, entries, watcher)
            pd.testing.assert_frame_equal(pd.read_csv(output / "details.csv"), merged)
            self.assertEqual((output / "first-details.csv").read_bytes(), first)
            self.assertEqual(len(completed), len(merged))

    def test_partial_download_resumes_and_verifies_hash(self):
        data = b"download fixture"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "staging" / "weights.safetensors"
            destination.parent.mkdir()
            part = destination.with_suffix(".part")
            part.write_bytes(data[:4])
            entry = {"size": len(data), "lfs": {"sha256": hashlib.sha256(data).hexdigest()}}

            def transfer(command):
                self.assertIn("-C", command)
                self.assertEqual(part.read_bytes(), data[:4])
                with part.open("ab") as handle:
                    handle.write(data[4:])
                return analyze.subprocess.CompletedProcess(command, 0)

            with patch.dict(os.environ, HF_TOKEN=""), patch.object(analyze.subprocess, "run", side_effect=transfer) as curl:
                analyze.stage_shard(root, destination, entry)
            curl.assert_called_once()
            self.assertEqual(destination.read_bytes(), data)
            self.assertFalse(part.exists())

    def test_authenticated_download_keeps_token_off_command_line(self):
        with patch.dict(os.environ, HF_TOKEN="fixture-token"), patch.object(analyze.subprocess, "run") as curl:
            analyze.hub_request(["https://huggingface.co/example"])
        self.assertNotIn("fixture-token", str(curl.call_args.args))
        self.assertEqual(curl.call_args.kwargs["input"], b"Authorization: Bearer fixture-token\n")


if __name__ == "__main__":
    unittest.main()
