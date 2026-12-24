"""Still/video finishing and temporal repair integrity contracts."""
import importlib,json,sys,types,unittest
from pathlib import Path
import torch
import numpy as np
p=types.ModuleType("porosh_shared_finish_test")
p.__path__=[str(Path(__file__).resolve().parents[1])]
sys.modules[p.__name__]=p
nodes=importlib.import_module(p.__name__+".PortraitFinish.portrait_nodes")
review=importlib.import_module(p.__name__+".VideoFinish.video_repair_review")

class FinishTests(unittest.TestCase):
    def setUp(self):
        self.rgb=torch.rand((3,40,48,3),generator=torch.Generator().manual_seed(41))*.6+.2
        self.a=torch.rand((3,40,48),generator=torch.Generator().manual_seed(42))
        self.image=torch.cat((self.rgb,self.a[...,None]),-1)
        self.mask=torch.zeros((3,40,48))
        self.mask[0,8:24,10:30]=1
        self.mask[2,12:32,8:28]=1

    def test_video_retouch_keeps_opacity_and_lost_frame(self):
        rgb,a,rgba,report=nodes.PoroshPortraitFinish().run(self.image,self.mask,"dodge","photoreal",.5,3.,0)
        self.assertEqual(tuple(rgba.shape),tuple(self.image.shape))
        self.assertTrue(torch.equal(a,self.a))
        self.assertTrue(torch.equal(rgb[self.mask==0],self.rgb[self.mask==0]))
        self.assertTrue(torch.equal(rgb[1],self.rgb[1]))
        self.assertGreater(float((rgb-self.rgb).abs().sum()),0)
        self.assertEqual(json.loads(report)["frames"][1]["status"],"unchanged")

    def test_donor_never_repeated(self):
        with self.assertRaisesRegex(ValueError,"no donor repetition"):
            nodes.PoroshPortraitFinish().run(self.rgb,self.mask,"restore_detail","photoreal",.5,3.,0,donor=self.rgb[:1])

    def test_still_and_batch_parity(self):
        node=nodes.PoroshPortraitFinish()
        rgb,a,rgba,report=node.run(self.image,self.mask,"local_contrast","photoreal",.5,3.,0)
        for i in range(3):
            one=node.run(self.image[i:i+1],self.mask[i:i+1],"local_contrast","photoreal",.5,3.,0)
            self.assertTrue(torch.equal(rgba[i:i+1],one[2]))

    def test_tone_batch_and_invalid_mask(self):
        ref=torch.zeros_like(self.mask);ref[:,25:39,0:20]=1
        rgb,a,rgba,report=nodes.PoroshToneMatch().run(self.image,self.mask,ref,.6,.35,3.,False)
        self.assertTrue(torch.equal(a,self.a))
        self.assertTrue(torch.equal(rgb[self.mask==0],self.rgb[self.mask==0]))
        self.mask[0,0,0]=2
        with self.assertRaises(ValueError):
            nodes.PoroshToneMatch().run(self.image,self.mask,ref,.6,.35,3.,False)

    def test_invented_texture_not_video(self):
        with self.assertRaisesRegex(ValueError,"still-image only"):
            nodes.PoroshPortraitFinish().run(self.rgb,self.mask,"microtexture","photoreal",.5,3.,0)

class TemporalTests(unittest.TestCase):
    def setUp(self):
        a=torch.rand((1,64,64,3),generator=torch.Generator().manual_seed(6))*.6+.2
        self.source=a.repeat(3,1,1,1)
        self.mask=torch.zeros((3,64,64));self.mask[:,12:52,12:52]=1
        self.edit=self.source.clone()
        self.edit[:,12:52,12:52]+=.04

    def test_stable_residual(self):
        passed,report=review.review_temporal(self.source,self.edit,self.mask)
        self.assertTrue(passed)
        self.assertEqual(report["verified_pairs"],2)

    def test_repair_flicker_rejected(self):
        self.edit[1,12:52,12:52]-=.08
        out,report,accepted=review.PoroshVideoRepairReview().run(self.source,self.edit,self.mask,True,.06,.2,True,.035)
        self.assertFalse(accepted)
        self.assertIs(out,self.source)
        self.assertGreater(json.loads(report)["temporal"]["verified_pairs"],0)

    def test_real_source_change_not_edit_flicker(self):
        self.source[1:]+=.02
        self.edit=self.source.clone()+self.mask[...,None]*.04
        passed,report=review.review_temporal(self.source,self.edit,self.mask)
        self.assertTrue(passed)

    def test_low_texture_uncertainty(self):
        src=torch.full_like(self.source,.4)
        passed,report=review.review_temporal(src,src+self.mask[...,None]*.04,self.mask)
        self.assertTrue(passed)
        self.assertEqual(report["verified_pairs"],0)
        self.assertEqual(report["unverified_pairs"],2)

if __name__=="__main__":unittest.main()
