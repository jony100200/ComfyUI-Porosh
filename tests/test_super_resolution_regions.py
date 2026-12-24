"""Separated region planning and list merge regression tests."""
import importlib
from pathlib import Path
import sys
import types
import unittest

import torch

pkg=types.ModuleType("porosh_multi_sr_test")
pkg.__path__=[str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__]=pkg
sr=importlib.import_module(pkg.__name__+".SuperResolution.super_resolution_regions")


class TestRegions(unittest.TestCase):
    def setUp(self):
        self.image=torch.full((1,64,128,3),.5)
        self.mask=torch.zeros((1,64,128))
        self.mask[:,10:20,8:18]=1
        self.mask[:,40:50,100:110]=1
        self.planner=sr.KSMultiRegionSRPlan()
        self.merge=sr.KSMultiRegionSRMerge()

    def plan(self,mask=None,context=4,max_regions=4,cap=.5):
        return self.planner.run(self.image,self.mask if mask is None else mask,context,max_regions,cap)

    def test_split_and_compose(self):
        crops,p,_=self.plan()
        self.assertEqual(len(crops),2)
        self.assertEqual(p.boxes,((4,6,22,24),(96,36,114,54)))
        self.assertEqual(self.merge.check_lazy_status([p],[1.],[0],[.1],[None]),["candidates"])
        edits=[torch.full((1,36,36,3),v) for v in (.9,.1)]
        out,m,_=self.merge.run([p],[1.],[0],[.1],edits)
        base,_,_=self.merge.run([p],[0.],[0],[.1])
        self.assertTrue(torch.equal(out[m==0],base[m==0]))
        self.assertLessEqual(float((out-base).abs().max()),.100001)
        self.assertGreater(float(out[0,25,20,0]),.59)
        self.assertLess(float(out[0,85,210,0]),.41)

    def test_context_overlap_merges(self):
        m=torch.zeros_like(self.mask)
        m[:,10:20,8:18]=1
        m[:,10:20,23:33]=1
        _,p,_=self.plan(m,4)
        self.assertEqual(p.boxes,((4,6,37,24),))

    def test_empty_mask_and_zero_strength(self):
        crops,p,_=self.plan(torch.zeros_like(self.mask))
        self.assertEqual(p.boxes,())
        self.assertEqual(len(crops),1)
        self.assertEqual(self.merge.check_lazy_status([p],[1.],[8],[.1],[None]),[])
        self.assertFalse(self.merge.run([p],[1.],[8],[.1])[1].any())
        _,p,_=self.plan()
        self.assertEqual(self.merge.check_lazy_status([p],[0.],[8],[.1],[None]),[])

    def test_sparse_component_bounds_match_reference(self):
        import cv2
        import numpy as np
        rng=np.random.default_rng(42)
        for count in (1,2,8):
            mask=np.zeros((128,256),np.float32)
            for i in range(count):
                x=4+i*31
                y=int(rng.integers(0,110))
                mask[y:y+7,x:x+9]=.6
            n,labels=cv2.connectedComponents(np.uint8(mask>0),connectivity=8)
            expected=[]
            for i in range(1,n):
                ys,xs=np.nonzero(labels==i)
                expected.append((int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1))
            self.assertEqual(sr.region_boxes(mask,0,8,1.),tuple(sorted(expected,key=lambda a:(a[1],a[0]))))

    def test_pathological_mask_rejected(self):
        import numpy as np
        mask=np.zeros((64,64),np.float32)
        mask[::3,::3]=1
        with self.assertRaisesRegex(ValueError,"64 components"):
            sr.region_boxes(mask,0,8,1.)

    def test_limits_and_bad_candidates(self):
        with self.assertRaises(ValueError):
            self.plan(max_regions=1)
        with self.assertRaises(ValueError):
            self.plan(cap=.05)
        _,p,_=self.plan()
        for edits in (None,[torch.zeros(1,36,36,3)], [torch.zeros(1,1,1,3)]*2):
            with self.assertRaises(ValueError):
                self.merge.run([p],[1.],[8],[.1],edits)


if __name__=="__main__":
    unittest.main()
