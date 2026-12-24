"""Synthetic tests for the clip-level integrity gate."""
import importlib
import json
from pathlib import Path
import sys
import types
import unittest

import torch
import numpy as np

pkg=types.ModuleType("porosh_review_test")
pkg.__path__=[str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__]=pkg
review=importlib.import_module(pkg.__name__+".VideoFinish.video_repair_review")


class TestReview(unittest.TestCase):
    def setUp(self):
        self.source=torch.full((3,24,24,3),.4)
        self.mask=torch.zeros(3,24,24)
        self.mask[:,6:18,6:18]=1
        self.edit=self.source.clone()
        self.edit[:,8:16,8:16]+=.05
        self.node=review.PoroshVideoRepairReview()

    def test_holds_unapproved(self):
        out,report,accepted=self.node.run(self.source,self.edit,self.mask,False,.06,.2)
        self.assertIs(out,self.source)
        self.assertFalse(accepted)
        self.assertTrue(json.loads(report)["screen_passed"])

    def test_accept_reviewed(self):
        out,report,accepted=self.node.run(self.source,self.edit,self.mask,True,.06,.2)
        self.assertIs(out,self.edit)
        self.assertTrue(accepted)

    def test_reject_one_bad_frame(self):
        self.edit[2,0,0]=.8
        out,report,accepted=self.node.run(self.source,self.edit,self.mask,True,.06,.2)
        self.assertIs(out,self.source)
        self.assertFalse(accepted)
        self.assertTrue(json.loads(report)["frames"][2]["outside_changed"])

    def test_reject_lost_region_edit(self):
        self.mask[1].zero_()
        self.assertFalse(self.node.run(self.source,self.edit,self.mask,True,.06,.2)[2])

    def test_reject_boundary(self):
        self.mask[:,6,:]=.2
        self.edit[:,6,:]=.55
        self.assertFalse(self.node.run(self.source,self.edit,self.mask,True,.06,.2)[2])

    def test_reject_nan_and_mismatched_frames(self):
        with self.assertRaises(ValueError):
            review.review_clip(self.source,self.edit[:2],self.mask)
        self.edit[0,8,8]=float("nan")
        with self.assertRaises(ValueError):
            review.review_clip(self.source,self.edit,self.mask)

    def test_exact_report_parity(self):
        rng=torch.Generator().manual_seed(19)
        source=torch.rand((4,19,31,3),generator=rng)
        candidate=source.clone()
        candidate[:,3:12,4:20]=torch.rand((4,9,16,3),generator=rng)
        masks=torch.rand((4,19,31),generator=rng)
        masks[:,0:3]=0
        for a,b,m in [(source,candidate,masks),
                      (source,candidate,masks[0]),
                      (source,candidate,masks[:1]),
                      (source.transpose(1,2),candidate.transpose(1,2),masks.transpose(1,2)),
                      (source,source,torch.zeros_like(masks)),
                      (source,candidate,torch.ones_like(masks))]:
            passed,report=review.review_clip(a,b,m)
            expected=[]
            changed=0
            for i in range(a.shape[0]):
                aa,bb=review.frame(a[i]),review.frame(b[i])
                mm=review._mask(m,i,*a.shape[:3])
                active=mm>0
                edge=active&(mm<=.25)
                delta=np.max(np.abs(aa-bb),axis=-1)
                outside=bool(np.any(delta[~active]>0))
                mean=float(delta[active].mean()) if active.any() else 0.
                boundary=float(delta[edge].mean()) if edge.any() else None
                flags=[]
                if outside: flags.append("outside mask changed")
                if mean>.20: flags.append("large regional change")
                if boundary is not None and boundary>.06: flags.append("boundary change")
                expected.append({"frame":i,"mean_change":mean,"boundary_change":boundary,
                                 "outside_changed":outside,"flags":flags})
                changed+=int(np.count_nonzero(delta))
            self.assertEqual(report["frames"],expected)
            self.assertEqual(report["changed_pixels"],changed)
            self.assertEqual(passed,not any(r["flags"] for r in expected))

    def test_reject_invalid_mask(self):
        self.mask[0,0,0]=2
        with self.assertRaises(ValueError):
            review.review_clip(self.source,self.edit,self.mask)


if __name__=="__main__":
    unittest.main()
