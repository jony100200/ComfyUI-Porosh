"""Regression tests for fused CPU extrema validation."""
import pathlib
import sys
import unittest
import torch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from core.tensor_validation import validate_cpu_values

class ValidationTests(unittest.TestCase):
    def test_float_types_and_exact_boundaries(self):
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            t=torch.tensor([-0.,0.,1.],dtype=dtype)
            validate_cpu_values(t,rgb=True)
            validate_cpu_values(torch.tensor([-8.,8.],dtype=dtype))
    def test_nonfinite_and_out_of_range(self):
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for v in (float("nan"),float("inf"),-float("inf"),-.25,1.25):
                t=torch.zeros(262145,dtype=dtype)
                for i in (0,131072,262144):
                    t[i]=v
                    with self.assertRaises(ValueError):
                        validate_cpu_values(t,rgb=True)
                    if not (-1e20<v<1e20):
                        with self.assertRaises(ValueError):
                            validate_cpu_values(t)
                    t[i]=0
    def test_uint8_exact_domain(self):
        t=torch.arange(256,dtype=torch.int32).to(torch.uint8)
        validate_cpu_values(t,rgb=True)
        with self.assertRaises(ValueError):
            validate_cpu_values(t.to(torch.int32),rgb=True)
    def test_layout_and_empty_rejected(self):
        with self.assertRaises(ValueError):
            validate_cpu_values(torch.empty(0))
        with self.assertRaises(ValueError):
            validate_cpu_values(torch.zeros(3,4).t())
    def test_input_unchanged(self):
        t=torch.rand(100,dtype=torch.float16)
        expected=t.clone()
        validate_cpu_values(t,rgb=True)
        self.assertTrue(torch.equal(t,expected))

if __name__=="__main__":
    unittest.main()
