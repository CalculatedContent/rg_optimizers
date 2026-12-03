import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from safetensors.numpy import save_file
import weightwatcher as ww

import analyze


class ShardRunTest(unittest.TestCase):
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
                self.assertTrue((output / "details.00003.partial.df").exists())
                resume = True
                analyze.benchmark_moe_shard(Path(directory), output, lambda path: watcher)
                analyze.benchmark_moe_shard(Path(directory), output, lambda path: watcher)
            self.assertEqual(stage.call_count, 2)
            self.assertEqual(calls, [2, 4, 1, 3])
            self.assertEqual(pd.read_csv(output / "details.00003.csv").layer_id.tolist(), calls)
            self.assertFalse((output / "details.00003.partial.df").exists())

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
            for filename, layers in zip(analyze.SHARDS, names):
                path = root / filename
                save_file({n + ".weight": rng.standard_normal((100, 96), dtype=np.float32)
                           for n in layers}, str(path))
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
            self.assertTrue(pd.read_pickle(output / "details.00001.df").empty)
            self.assertEqual(len(pd.read_pickle(output / "details.00002.df")), 3)
            self.assertEqual(len(pd.read_pickle(output / "details.00003.partial.df")), 1)
            self.assertFalse((output / "details.df").exists())
            self.assertFalse((output / "details.csv").exists())
            first = (output / "first-details.csv").read_bytes()

            analyze.process_shards(root, output, entries, watcher)
            merged = pd.read_pickle(output / "details.df")
            self.assertEqual(merged.name.tolist(), completed)
            self.assertEqual(len(set(completed)), 5)
            self.assertNotIn(analyze.PILOT_EXCLUSION, completed)
            self.assertTrue({"alpha", "ERG_gap", "num_traps", "analysis_seconds"} <= set(merged.columns))
            self.assertTrue((merged.analysis_seconds >= 0).all())
            shard_two = pd.read_pickle(output / "details.00002.df")
            shard_three = pd.read_pickle(output / "details.00003.df")
            self.assertEqual(merged.layer_id[:3].tolist(), shard_two.layer_id.tolist())
            self.assertEqual(merged.layer_id[3:].tolist(),
                             [shard_two.layer_id.max() + 1, shard_two.layer_id.max() + 2])
            self.assertEqual(merged.source_layer_id[3:].tolist(), shard_three.layer_id.tolist())
            self.assertEqual(pd.read_csv(output / "details.csv").name.tolist(), completed)
            self.assertTrue(all((root / e["rfilename"]).is_file() for e in entries))
            self.assertFalse(list((output / "staging").rglob("*.safetensors")))

            analyze.process_shards(root, output, entries, watcher)
            pd.testing.assert_frame_equal(pd.read_pickle(output / "details.df"), merged)
            self.assertEqual((output / "first-details.csv").read_bytes(), first)
            self.assertEqual(len(completed), 5)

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

            with patch.object(analyze.subprocess, "run", side_effect=transfer) as curl:
                analyze.stage_shard(root, destination, entry)
            curl.assert_called_once()
            self.assertEqual(destination.read_bytes(), data)
            self.assertFalse(part.exists())


if __name__ == "__main__":
    unittest.main()
