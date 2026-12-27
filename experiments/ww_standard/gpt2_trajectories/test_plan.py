import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import steps

class Plan(unittest.TestCase):
    def test_queue(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(steps, 'ROOT', Path(tmp)):
            p=Path(tmp)/'plan.csv'
            head='repo,step,revision,weight_sha256,source\n'
            p.write_text(head)
            pins, index, new = steps.validate()
            self.assertEqual(len(pins),5)
            self.assertFalse(new)
            orig=index[0]
            row='{repo},10,{revision},{weight_sha256},https://example.org\n'.format(**orig)
            p.write_text(head+row)
            with self.assertRaises(AssertionError):
                steps.validate()
            candidate=row.replace(orig['weight_sha256'],'a'*64)
            p.write_text(head+candidate)
            self.assertEqual(len(steps.validate()[2]),1)
            p.write_text(head+candidate+candidate)
            with self.assertRaises(AssertionError):
                steps.validate()
            p.write_text(head+candidate.replace(orig['revision'],'main'))
            with self.assertRaises(AssertionError):
                steps.validate()
