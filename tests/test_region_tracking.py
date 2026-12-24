"""Synthetic CPU-only regression tests for region tracking and planning."""
import importlib
import json
from pathlib import Path
import sys
import types
import unittest

import cv2
import numpy as np
import torch

pkg=types.ModuleType("porosh_tracking_test")
pkg.__path__=[str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__]=pkg
tracking=importlib.import_module(pkg.__name__+".VideoFinish.region_tracking")
quality=importlib.import_module(pkg.__name__+".VideoFinish.region_quality")
video=importlib.import_module(pkg.__name__+".KSVideoDetail.video_regions")


def sequence():
    rng=np.random.default_rng(41)
    rgb=np.full((128,128,3),.15,np.float32)
    rgb[32:80,32:80]=rng.uniform(.1,.9,(48,48,3))
    mask=np.zeros((128,128),np.float32)
    mask[32:80,32:80]=1
    frames=[cv2.warpAffine(rgb,np.float32([[1,0,i*3],[0,1,i*2]]),
                           (128,128),borderValue=(.15,.15,.15)) for i in range(5)]
    return torch.from_numpy(np.stack(frames)),torch.from_numpy(mask)[None]


class TestTracking(unittest.TestCase):
    def test_gradual_scale_change(self):
        images,seed=sequence()
        base=images[0].numpy()
        frames=[cv2.warpAffine(base,cv2.getRotationMatrix2D((56,56),0,1+.04*i),
                               (128,128),borderValue=(.15,.15,.15)) for i in range(5)]
        masks,report=tracking.track(torch.from_numpy(np.stack(frames)),seed,128)
        self.assertEqual(json.loads(report)["frames"][-1]["status"],"tracked")
        self.assertGreater(float(masks[-1].sum()),float(masks[0].sum())*1.15)

    def test_occluded_subject_is_not_repaired(self):
        images,seed=sequence()
        images[2:]=.15
        masks,report=tracking.track(images,seed,128)
        self.assertEqual(float(masks[2:].sum()),0)

    def test_translation(self):
        images,seed=sequence()
        masks,report=tracking.track(images,seed,128)
        self.assertEqual(json.loads(report)["frames"][-1]["status"],"tracked")
        self.assertGreater(float(masks[-1,40:88,44:92].mean()),.9)
        self.assertLess(float(masks[-1,:30].sum()),1)

    def test_cut_stops_and_stays_stopped(self):
        images,seed=sequence()
        images[2].fill_(1)
        masks,report=tracking.track(images,seed,128)
        self.assertEqual(float(masks[2:].sum()),0)
        self.assertEqual(json.loads(report)["frames"][-1]["status"],"reseed required")

    def test_flat_subject_stops(self):
        images,seed=sequence()
        images.fill_(.5)
        masks,_=tracking.track(images,seed,128)
        self.assertEqual(float(masks[1:].sum()),0)

    def test_invalid_seed(self):
        images,seed=sequence()
        with self.assertRaises(ValueError):
            tracking.track(images,seed*0,128)
        with self.assertRaises(ValueError):
            tracking.track(images,seed.expand(5,-1,-1),128)

    def test_no_proposal_when_missing(self):
        images,seed=sequence()
        mask,report,proposed=quality.PoroshRegionQuality().run(images,seed*0,24,160,.015)
        self.assertFalse(proposed)
        self.assertEqual(float(mask.sum()),0)

    def test_small_and_blurry_region(self):
        images,seed=sequence()
        images.fill_(.5)
        mask,report,proposed=quality.PoroshRegionQuality().run(images,seed,24,160,.015)
        self.assertTrue(proposed)
        torch.testing.assert_close(mask,seed.expand(5,-1,-1))
        self.assertEqual(json.loads(report)["frames"][0]["local_detail"],0)

    def test_tiny_region_not_guessed(self):
        images,seed=sequence()
        seed.zero_()
        seed[:,20:24,20:24]=1
        mask,report,proposed=quality.PoroshRegionQuality().run(images,seed,24,160,.015)
        self.assertFalse(proposed)
        self.assertEqual(json.loads(report)["frames"][0]["status"],"insufficient source detail")

    def test_track_crop_stitch_preserves_background(self):
        images,seed=sequence()
        masks,_=tracking.track(images,seed,128)
        crop,cm,region,*_=video.KSVideoCharacterCrop().run(images,masks,128,.1,"adaptive")
        result,=video.KSVideoCharacterStitch().run(images,torch.zeros_like(crop),region,1.,0)
        torch.testing.assert_close(result[masks==0],images[masks==0],rtol=0,atol=0)
        self.assertLess(float(result[4,55,60].mean()),.1)


if __name__=="__main__":
    unittest.main()
