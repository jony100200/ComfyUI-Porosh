"""Synthetic tests for masked moving-crop geometry and inverse compositing."""
import unittest
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from KSVideoDetail.video_regions import KSVideoCharacterCrop, KSVideoCharacterStitch
from KSVideoDetail.tracked import plan_boxes


class MovingCropTests(unittest.TestCase):
    def setUp(self):
        self.frames = torch.zeros((5,64,96,3))
        self.mask = torch.zeros((5,64,96))
        for i, (x,y,s) in enumerate(((3,5,6),(15,8,10),(0,0,0),(45,18,14),(70,30,20))):
            self.mask[i,y:y+s,x:x+s] = 1

    def test_modes_contain_subject(self):
        for mode in ("tracked","adaptive"):
            boxes, missing = plan_boxes(self.mask,.15,mode)
            self.assertEqual(missing,1)
            self.assertEqual(boxes[2],boxes[1])
            for i,(x0,y0,x1,y1) in enumerate(boxes):
                self.assertEqual(self.mask[i,y0:y1,x0:x1].sum(),self.mask[i].sum())
                self.assertTrue(0<=x0<x1<=96 and 0<=y0<y1<=64)

    def test_stitch_preserves_background_and_missing_frames(self):
        for mode in ("fixed","tracked","adaptive"):
            crops, masks, region, *_ = KSVideoCharacterCrop().run(self.frames,self.mask,128,.15,mode)
            candidate = torch.ones_like(crops)
            out, = KSVideoCharacterStitch().run(self.frames,candidate,region,1,0)
            self.assertTrue(torch.equal(out[self.mask==0],self.frames[self.mask==0]))
            torch.testing.assert_close(out[self.mask==1],torch.ones_like(out[self.mask==1]),atol=1e-6,rtol=0)
            self.assertEqual(tuple(out.shape),tuple(self.frames.shape))

    def test_empty_masks_rejected(self):
        with self.assertRaises(ValueError):
            plan_boxes(torch.zeros_like(self.mask),.15,"adaptive")

    def test_tracked_size_constant(self):
        boxes,_ = plan_boxes(self.mask,.15,"tracked")
        self.assertEqual(len({(b[2]-b[0],b[3]-b[1]) for b in boxes}),1)

    def test_adaptive_canvas_grows_in_source_space(self):
        boxes,_ = plan_boxes(self.mask,.15,"adaptive")
        self.assertGreater(boxes[-1][2]-boxes[-1][0],boxes[0][2]-boxes[0][0])

    def test_fixed_default_preserved(self):
        a=KSVideoCharacterCrop().run(self.frames,self.mask,128,.15)
        b=KSVideoCharacterCrop().run(self.frames,self.mask,128,.15,"fixed")
        self.assertTrue(torch.equal(a[0],b[0]))
        self.assertEqual(a[2]["box"],b[2]["box"])

if __name__ == "__main__":
    unittest.main()
