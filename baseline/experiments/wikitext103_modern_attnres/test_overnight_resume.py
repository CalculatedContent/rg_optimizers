"""Check the overnight clock and the shared trainer's restart path without TPU hardware."""
import argparse
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from transformers import GPTNeoXConfig

from residual_model import build_decoder
import run
from tuned_train import train


class OvernightResumeTests(unittest.TestCase):
    def test_expired_window_does_not_launch_a_segment(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            args = argparse.Namespace(work=work, residual_mode="hybrid", action="start",
                                      stop_at_unix=1, ww_python=None)
            plan = {"total_steps": 45500, "steps_per_epoch": 910}
            with patch.object(run, "protocol", return_value=(None, None, plan)):
                with patch.object(run.subprocess, "run") as launch:
                    run.campaign(args)
                    launch.assert_not_called()
            self.assertIn("overnight window", (work / "status").read_text())
            self.assertEqual(json.loads((work / "protocol.json").read_text()), plan)

    def test_hybrid_resume_matches_continuous_training(self):
        config = GPTNeoXConfig(vocab_size=67, hidden_size=16, num_attention_heads=2,
                               num_key_value_heads=1, intermediate_size=32, num_hidden_layers=2,
                               max_position_embeddings=8, hidden_dropout=0., attention_dropout=0.,
                               residual_mode="hybrid")
        sizes = {"train": 1025, "validation": 65, "test": 53}
        tokens = {name: (np.arange(n) % config.vocab_size).astype("<u2")
                  for name, n in sizes.items()}
        schedule = dict(run.RECIPE, seed=42, context=4, batch=128, epochs=2, schedule_steps=4,
                        warmup_steps=1, eval_every=1, full_train_eval=True,
                        min_lr_ratio=0.1, schedule="cosine")

        with TemporaryDirectory() as tmp:
            def segment(label, endpoint):
                work = Path(tmp) / label
                args = argparse.Namespace(work=work, arm="adamw", device="cpu", batch=128,
                                          microbatch=32, run_id="hybrid")
                train(args, config, tokens, {"tokens": sizes}, dict(schedule, stop_step=endpoint),
                      model_factory=build_decoder)
                return work / "runs" / "hybrid"

            threads = torch.get_num_threads()
            self.addCleanup(torch.set_num_threads, threads)
            torch.set_num_threads(1)
            continuous = segment("continuous", 4)
            resumed = segment("interrupted", 2)
            sidecar = resumed / "metrics-00000002.json"
            sidecar.unlink()
            segment("interrupted", 4)
            self.assertTrue(sidecar.is_file())
            a, b = [torch.load(path / "step-00000004.pt", weights_only=True)
                    for path in (continuous, resumed)]
            for name in a["model"]:
                torch.testing.assert_close(a["model"][name], b["model"][name], rtol=0, atol=0)
            for param in a["optimizer"]["state"]:
                for key, value in a["optimizer"]["state"][param].items():
                    torch.testing.assert_close(value, b["optimizer"]["state"][param][key], rtol=0, atol=0)
            for field in ("tokens_seen", "validation_ppl", "test_ppl", "train_full_ppl"):
                self.assertEqual(a["metrics"][field], b["metrics"][field])


if __name__ == "__main__":
    unittest.main()
