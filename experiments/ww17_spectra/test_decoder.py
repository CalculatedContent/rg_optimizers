import unittest
import numpy as np
from decoder import unpack_q, unpack_linear

class DecoderTests(unittest.TestCase):
    def test_interleaved_output_gate(self):
        w=np.arange(24).reshape(12,2)
        q,gate=unpack_q(w,3,2)
        np.testing.assert_equal(q,w[[0,1,4,5,8,9]])
        np.testing.assert_equal(gate,w[[2,3,6,7,10,11]])
        with self.assertRaises(ValueError):
            unpack_q(w[:6],3,2)

    def test_delta_net(self):
        w=np.arange(24).reshape(12,2)
        q,k,v=unpack_linear(w,2,8)
        np.testing.assert_equal(q,w[:2])
        np.testing.assert_equal(k,w[2:4])
        np.testing.assert_equal(v,w[4:])
        with self.assertRaises(ValueError):
            unpack_linear(w,2,4)

    def test_hub_filename(self):
        from weights import _weights
        files=[f'model.safetensors-{i:05}-of-00011.safetensors' for i in range(1,12)]
        self.assertEqual(_weights('Qwen/Qwen3.5-27B',files),files)
