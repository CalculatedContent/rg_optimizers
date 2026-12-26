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

    def test_direct_alpha_and_partial_slope(self):
        import pandas as pd
        import json
        from luciole_summary import report
        roles = [(i, k) for i in range(24) for k in ('K','Q','V','O','up','down')]
        roles.append((-1, 'token_embedding'))
        mats = [dict(block=b,role=k,scope='native',names=k) for b,k in roles]
        data = pd.DataFrame([dict(ww_block=b,ww_role=k,ww_names=k,ww_scope='native',
                                  ww_estimator=e,status='success',gram_effective_rank=2 if k=='K' else 1,
                                  alpha=2 if k=='K' else 3,ww_error='')
                             for b,k in roles for e in campaign.EST])
        bad = (data.ww_block == 1) & (data.ww_role == 'Q') & (data.ww_estimator == 'Slope-MP')
        data.loc[bad,'status'] = 'failed'
        data.loc[bad,'ww_error'] = 'fit failed'
        plan = dict(tag='test', step=1, tokens=10, context='256', tokenizer_pin='t',
                    config_pin='c', weights_pin='w')
        record = dict(checkpoint=dict(plan,matrix_inventory=mats,config_sha256='c',
                                       weights_sha256='w',tokenizer_sha256='t'),
                      preflight='passed', scores={'test':dict(target_sha='t',labels_sha='l',ppl=8)}, issues=[])
        with tempfile.TemporaryDirectory() as d, patch('luciole_summary.check_score'):
            root = Path(d)
            (root/'0').mkdir()
            (root/'0'/'record.json').write_text(json.dumps(record))
            data.to_parquet(root/'0'/'metrics.parquet',index=False)
            report([plan],root)
            result = pd.read_csv(root/'luciole_alpha_ppl.csv').iloc[0]
            self.assertAlmostEqual(result['MLE_KQ_alpha'], 7/3)
            self.assertEqual(result['Slope-MP_KQ_n'], 47)
            self.assertEqual(result['MLE_projections_n'], 144)
            self.assertEqual(result['MLE_all_native_n'], 145)
            from luciole_summary import plot
            import xml.etree.ElementTree as ET
            points = pd.DataFrame([dict(result, tag='phase1-step0001000'), dict(result, tag='phase2-step0020000')])
            plot(points, root/'check.svg')
            self.assertEqual(len(ET.parse(root/'check.svg').findall('.//{*}circle')),20)

    def test_pin_resolution(self):
        import csv
        from resolve_luciole import resolve
        with open('luciole_sources.csv') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 13)
        lines = [f"2026-12-26T03:15:59Z DIGEST {r['tag']} {'f'*64} {i:064x}" for i,r in enumerate(rows, 1)]
        for bad in [lines[:-1], lines[::-1], lines + lines[:1], [lines[0].replace('f'*64,'d'*64)]+lines[1:]]:
            with self.assertRaises(ValueError):
                resolve(rows, '\n'.join(bad))
        self.assertEqual(resolve(rows, '\n'.join(lines))[-1]['weights_pin'], f'{13:064x}')
