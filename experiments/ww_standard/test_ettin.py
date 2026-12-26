import unittest
from transformers import ModernBertDecoderConfig, ModernBertDecoderForCausalLM
from measure import projections
from inventory import matrix_inventory
import torch

class EttinLayout(unittest.TestCase):
    def test_native_and_logical_roles(self):
        c=ModernBertDecoderConfig(vocab_size=64,hidden_size=16,intermediate_size=24,
            num_hidden_layers=3,num_attention_heads=2,pad_token_id=0,bos_token_id=1,
            eos_token_id=2,cls_token_id=1,sep_token_id=2,max_position_embeddings=256,
            local_attention=16,tie_word_embeddings=True)
        m=ModernBertDecoderForCausalLM(c).eval()
        mats=matrix_inventory(m,projections)
        self.assertEqual(len([1 for b,r,t,x in mats if x['ww_scope']=='native']),3*6+2)
        self.assertEqual(len([1 for b,r,t,x in mats if x['ww_scope']=='derived']),3*2)
        for b,r,t,x in mats:
            if r=='up':
                self.assertTrue(torch.equal(t,m.model.layers[b].mlp.Wi.weight[:24]))
            if r=='gate':
                self.assertTrue(torch.equal(t,m.model.layers[b].mlp.Wi.weight[24:]))
            if r=='token_embedding':
                self.assertIn('decoder.weight',x['ww_names'])
        with torch.no_grad():
            x=torch.arange(32).reshape(1,-1)%64
            self.assertEqual(tuple(m(x,use_cache=False).logits.shape),(1,32,64))
