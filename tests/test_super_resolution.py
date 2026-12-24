"""CPU regression tests for native-resolution planning and lazy SR composition."""
import importlib
from pathlib import Path
import sys
import types
import unittest

import torch

pkg=types.ModuleType("porosh_sr_test")
pkg.__path__=[str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__]=pkg
sr=importlib.import_module(pkg.__name__+".SuperResolution.super_resolution")


class TestSR(unittest.TestCase):
    def setUp(self):
        self.image=torch.full((1,64,80,3),.5)
        self.mask=torch.zeros((1,64,80))
        self.mask[:,20:36,24:40]=1
        self.planner=sr.KSSuperResolutionPlan()
        self.finish=sr.KSImageSuperResolution()

    def plan(self,mode,mask=None,context=4,cap=.5):
        return self.planner.run(self.image,mode,context,cap,mask)

    def test_fast_no_backend(self):
        _,p,_=self.plan("Fast")
        self.assertEqual(self.finish.check_lazy_status(p,1,0,.15),[])
        out,m,_=self.finish.run(p,1,0,.15)
        self.assertEqual(tuple(out.shape),(1,128,160,3))
        self.assertFalse(m.any())

    def test_quality_exact_candidate(self):
        crop,p,_=self.plan("Quality")
        self.assertIs(crop,self.image)
        self.assertEqual(self.finish.check_lazy_status(p,1,8,.15),["candidate"])
        candidate=torch.full((1,128,160,3),.7)
        out,m,_=self.finish.run(p,1,8,.15,candidate)
        self.assertTrue(torch.equal(out,candidate))
        self.assertTrue(torch.all(m==1))

    def test_balanced_native_crop_and_bounded_blend(self):
        crop,p,_=self.plan("Balanced",self.mask)
        self.assertEqual(p.box,(20,16,44,40))
        self.assertEqual(tuple(crop.shape),(1,24,24,3))
        candidate=torch.ones((1,48,48,3))
        out,m,_=self.finish.run(p,1,2,.10,candidate)
        _,f,_=self.plan("Fast")
        baseline,_,_=self.finish.run(f,1,2,.10)
        self.assertTrue(torch.equal(out[m==0],baseline[m==0]))
        self.assertTrue(torch.all(m[0,40:72,48:80]>=0))
        self.assertFalse(m[0,:40].any())
        self.assertFalse(m[0,72:].any())
        self.assertFalse(m[0,:,:48].any())
        self.assertFalse(m[0,:,80:].any())
        self.assertGreater(float((out-baseline).max()),.05)
        self.assertLessEqual(float((out-baseline).abs().max()),.100001)

    def test_empty_mask_skips(self):
        _,p,_=self.plan("Balanced",torch.zeros_like(self.mask))
        self.assertEqual(self.finish.check_lazy_status(p,1,8,.15),[])
        self.assertFalse(self.finish.run(p,1,8,.15)[1].any())

    def test_zero_strength_skips(self):
        _,p,_=self.plan("Quality")
        self.assertEqual(self.finish.check_lazy_status(p,0,8,.15),[])
        self.assertFalse(self.finish.run(p,0,8,.15)[1].any())

    def test_invalid_mask_or_area(self):
        with self.assertRaises(ValueError):
            self.plan("Balanced")
        with self.assertRaises(ValueError):
            self.plan("Balanced",torch.ones_like(self.mask))
        with self.assertRaises(ValueError):
            self.plan("Balanced",torch.full_like(self.mask,float("nan")))

    def test_missing_wrong_nonfinite_candidate(self):
        _,p,_=self.plan("Quality")
        for c in (None,torch.zeros_like(self.image),torch.full((1,128,160,3),float("nan"))):
            with self.subTest(candidate=c is None),self.assertRaises(ValueError):
                self.finish.run(p,1,8,.15,c)

    def test_edge_crop_no_padding_resize(self):
        m=torch.zeros_like(self.mask);m[:,:8,:8]=1
        crop,p,_=self.plan("Balanced",m)
        self.assertEqual(p.box,(0,0,12,12))
        self.assertEqual(tuple(crop.shape),(1,12,12,3))


if __name__=="__main__":
    unittest.main()
