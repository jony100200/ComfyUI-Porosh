"""Regression coverage for the shared deterministic enhancement donor lane."""
import importlib
from pathlib import Path
import sys
import types
import unittest

import cv2
import numpy as np
import torch

pkg=types.ModuleType("porosh_donor_test")
pkg.__path__=[str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__]=pkg
regional=importlib.import_module(pkg.__name__+".KSMotionCheck.regional")


class TestDonor(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42)
        target=np.full((64,64,3),.5,np.float32)
        texture=rng.uniform(-.09,.09,(32,32,1)).astype(np.float32)
        target[16:48,16:48]+=texture
        self.donor=torch.from_numpy(target)[None]
        self.base=torch.from_numpy(cv2.GaussianBlur(target,(0,0),1.5))[None]
        self.mask=torch.zeros((1,64,64))
        self.mask[:,12:52,12:52]=1
        self.node=regional.KSDeterministicEnhance()

    def test_recover_existing_detail(self):
        out,=self.node.run(self.base,1,1.,2.,0.,.15,self.mask,self.donor)
        before=(self.base-self.donor).square().mean().item()
        after=(out-self.donor).square().mean().item()
        self.assertLess(after,before*.5)
        torch.testing.assert_close(out[self.mask==0],self.base[self.mask==0],rtol=0,atol=0)
        self.assertLessEqual(float((out-self.base).abs().max()),.150001)

    def test_same_source_unchanged(self):
        out,=self.node.run(self.donor,1,1.,2.,0.,.15,self.mask,self.donor)
        torch.testing.assert_close(out,self.donor,rtol=0,atol=0)

    def test_reject_obvious_mismatch(self):
        with self.assertRaisesRegex(ValueError,"mismatch"):
            self.node.run(self.base,1,1.,2.,0.,.15,self.mask,torch.zeros_like(self.donor))

    def test_no_broadcast_donor_for_video(self):
        with self.assertRaises(ValueError):
            self.node.run(self.base.expand(2,-1,-1,-1),1,1.,2.,0.,.15,self.mask,self.donor)

    def test_empty_mask(self):
        out,=self.node.run(self.base,1,1.,2.,0.,.15,torch.zeros_like(self.mask),self.donor)
        torch.testing.assert_close(out,self.base,rtol=0,atol=0)

    def test_legacy_sharpen(self):
        out,=self.node.run(self.base,1,.35,1.,.012,.045)
        self.assertEqual(out.shape,self.base.shape)

    def test_zero_strength_is_identity(self):
        out,=self.node.run(self.base,1,0.,2.,0.,.15,self.mask,self.donor)
        self.assertIs(out,self.base)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            self.node.run(self.base,1,float("nan"),2.,0.,.15)


if __name__=="__main__":
    unittest.main()
