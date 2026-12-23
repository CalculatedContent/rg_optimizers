"""Offline checks for snapshot coverage, Hub revision identity, and safe loading."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import torch
from safetensors.torch import save
from ladder import sources


class SourceTests(unittest.TestCase):
    def test_snapshot(self):
        rows = json.loads(Path(__file__).with_name("checkpoints.json").read_text())
        self.assertEqual(Counter(r["repo"] for r in rows),
                         dict(zip(sources.REPOS, (42,39,75,75,234,154,154,154,154,154))))
        self.assertEqual(len(rows), len({(r["repo"],r["seed"],r["step"]) for r in rows}))
        self.assertEqual(len(rows), len({r["sha"] for r in rows}))
        for repo in sources.REPOS:
            items = [r for r in rows if r["repo"] == repo]
            self.assertEqual(sum("aliases" in r for r in items), 1)
            if repo.startswith("EleutherAI/"):
                self.assertEqual([r["step"] for r in items],
                                 [0, *(2**i for i in range(10)), *range(1000,143001,1000)])
            else:
                self.assertEqual({r["seed"] for r in items}, {"default","small-aux-2","small-aux-3"})

    @patch.object(sources, "_metadata")
    @patch.object(sources, "_json")
    def test_pagination_seeds_and_content_alias(self, get, metadata):
        def ref(name, sha):
            return dict(name=name,targetCommit=sha*40)
        get.side_effect = [
            (dict(branches=[ref("step3-seed-aux","1"), ref("main","2")]), "page2"),
            (dict(branches=[ref("step12-seed-default","3")], tags=[ref("step2-seed-default","4")]), None),
        ]
        metadata.return_value={"model.safetensors":{"lfs":{"sha256":"f"*64}}}
        rows=sources.discover(sources.REPOS[0])
        self.assertEqual([(r["seed"],r["step"]) for r in rows],[("aux",3),("default",2),("default",12)])
        self.assertEqual(rows[-1]["aliases"][0]["sha"],"2"*40)
        self.assertEqual(rows[-1]["sha"],"3"*40)
        self.assertEqual(rows[-1]["aliases"][0]["sha256"],"f"*64)

    @patch.object(sources, "_metadata", return_value={})
    def test_preserve_unmatched_main(self, _):
        rows=sources._inventory(sources.REPOS[0],[
            dict(name="step25",targetCommit="d"*40),dict(name="main",targetCommit="a"*40)])
        self.assertEqual([r["revision"] for r in rows],["step25","main"])

    @patch.object(sources, "_metadata")
    @patch.object(sources, "_request")
    def test_safe_roundtrip(self, request, metadata):
        src={"config.json":b'{"d_model":4}',"model.safetensors":save({"x":torch.eye(4)})}
        metadata.return_value={n:dict(rfilename=n,size=len(v),lfs={"sha256":sha256(v).hexdigest()})
                               for n,v in src.items()}
        def get(url, read):
            self.assertIn("/" + "e"*40 + "/",url)
            resp = MagicMock(headers={})
            resp.iter_content.return_value=[src[url.split("/")[-1]]]
            return read(resp)
        request.side_effect=get
        rec=dict(repo=sources.REPOS[0],sha="e"*40)
        with tempfile.TemporaryDirectory() as d:
            cfg, state = sources.load_checkpoint(rec, d)
            self.assertEqual(cfg["d_model"],4)
            self.assertEqual(len(rec["files"]),2)
            metadata.return_value["model.safetensors"]["lfs"]["sha256"]="d"*64
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                sources.load_checkpoint(rec,d)
        self.assertTrue(torch.equal(state["x"],torch.eye(4)))

    @patch("ladder.sources.time.sleep")
    @patch("requests.get")
    def test_rate_limit(self, get, sleep):
        first=MagicMock(status_code=429,headers={"RateLimit": '"api";r=0;t=77'})
        second=MagicMock(status_code=200, headers={})
        for mock in first, second:
            mock.__enter__.return_value=mock
        get.side_effect = [first,second]
        self.assertEqual(sources._request("https://huggingface.co/mock",lambda r:r.status_code),200)
        self.assertGreaterEqual(sleep.call_args.args[0],77)
