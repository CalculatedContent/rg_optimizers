"""Offline test of the installed Nemotron implementation and both inventory scopes."""
import unittest
from unittest.mock import patch
import tempfile
import hashlib
from pathlib import Path

import torch
from transformers import NemotronConfig, NemotronForCausalLM
from transformers.modeling_utils import no_init_weights

from inventory import matrix_inventory
import luciole_model
import luciole
import measure
import campaign


class LucioleTests(unittest.TestCase):
    def test_nemotron(self):
        cfg = NemotronConfig(num_hidden_layers=2, hidden_size=32, intermediate_size=64,
                             num_attention_heads=4, num_key_value_heads=1, vocab_size=128,
                             head_dim=8, hidden_act='relu2', partial_rotary_factor=0.5,
                             rope_theta=10000, max_position_embeddings=256, norm_eps=1e-5,
                             tie_word_embeddings=True, use_cache=False,
                             attn_implementation='sdpa')
        model = NemotronForCausalLM(cfg).eval()
        with no_init_weights():
            clone = NemotronForCausalLM(cfg).eval()
        clone.tie_weights()
        clone.load_state_dict(model.state_dict(), strict=True)
        self.assertIs(clone.lm_head.weight, clone.model.embed_tokens.weight)
        rows = matrix_inventory(clone, luciole_model.projections)
        self.assertEqual(len(rows), 13)
        self.assertTrue(all(m["ww_scope"] == 'native' for _,_,_,m in rows))
        self.assertEqual([list(t.shape) for _,k,t,_ in rows if k == 'K'], [[8,32]]*2)
        ids = torch.arange(12).unsqueeze(0)
        with torch.no_grad():
            torch.testing.assert_close(clone.lm_head(clone.base_model(input_ids=ids).last_hidden_state),
                                       model(input_ids=ids).logits)
        # Force the same small model through chunked and full-logit scoring.
        tok = unittest.mock.Mock()
        tok.encode.return_value = [i % 128 for i in range(34000)]
        r = dict(context='256', bos='', nominal_M=1, architecture='nemotron')
        full = measure.evaluate(clone, tok, r, 'synthetic')
        with patch.object(clone.config, 'vocab_size', 128000):
            chunked = measure.evaluate(clone, tok, r, 'synthetic')
        campaign.check_score(chunked, 256)
        self.assertEqual(chunked['labels_sha'], full['labels_sha'])
        self.assertAlmostEqual(chunked['loss'], full['loss'], places=5)

    def test_hash_guard(self):
        session = unittest.mock.MagicMock()
        resp = session.get.return_value.__enter__.return_value
        resp.status_code = 200
        resp.iter_content.return_value = [b'abc']
        with tempfile.TemporaryDirectory() as d, patch('luciole.time.sleep'):
            dest = Path(d)/'data'
            luciole.download(session, '', dest, 3, hashlib.sha256(b'abc').hexdigest())
            self.assertEqual(dest.read_bytes(), b'abc')
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                luciole.download(session, '', dest, 3, '0'*64)
            self.assertFalse(dest.exists())
