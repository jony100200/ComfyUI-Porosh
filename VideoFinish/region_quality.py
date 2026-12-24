"""Advisory region quality assessment for selective video enhancement."""
from __future__ import annotations

import json
import math

import cv2
import numpy as np
import torch

from .region_tracking import MASK_BYTES
from ..KSMotionCheck.regional import check, frame, mask_frame


class PoroshRegionQuality:
    CATEGORY = "Porosh/03 Review"
    DESCRIPTION = ("Measure local detail and apparent region size. Propose a weighted "
                   "repair mask; missing or tiny regions are held for review. "
                   "These metrics cannot verify anatomy or identity.")
    RETURN_TYPES = ("MASK", "STRING", "BOOLEAN")
    RETURN_NAMES = ("proposed_mask", "report", "has_proposal")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "mask": ("MASK",),
            "min_detail_px": ("INT", {"default": 24, "min": 8, "max": 128}),
            "target_detail_px": ("INT", {"default": 160, "min": 32, "max": 1024}),
            "sharpness_threshold": ("FLOAT", {"default": .015, "min": .001, "max": .2, "step": .001}),
        }}

    def run(self, images, mask, min_detail_px, target_detail_px, sharpness_threshold):
        n,h,w = check(images)
        if (n>900 or n*h*w*4>MASK_BYTES or not 8<=min_detail_px<target_detail_px<=1024
                or not math.isfinite(sharpness_threshold) or not .001<=sharpness_threshold<=.2):
            raise ValueError("Invalid quality limits or clip exceeds 256 MiB mask budget")
        out = torch.zeros((n,h,w),dtype=torch.float32)
        records = []
        for i in range(n):
            m = mask_frame(mask,i,n,h,w)
            ys = np.flatnonzero((m>.5).any(axis=1))
            xs = np.flatnonzero((m>.5).any(axis=0))
            if not len(ys):
                records.append({"frame":i,"status":"no reliable region","weight":0.})
                continue
            y0,y1,x0,x1 = ys[0],ys[-1]+1,xs[0],xs[-1]+1
            size = int(min(y1-y0,x1-x0))
            if size < min_detail_px:
                records.append({"frame":i,"status":"insufficient source detail","size_px":size,"weight":0.})
                continue
            rgb = frame(images[i,y0:y1,x0:x1])
            if rgb.min()<0 or rgb.max()>1:
                raise ValueError("Expected RGB in [0, 1]")
            gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
            inner = cv2.erode(np.uint8(m[y0:y1,x0:x1]>.5),np.ones((3,3),np.uint8),
                              borderType=cv2.BORDER_CONSTANT,borderValue=0)!=0
            if not inner.any():
                records.append({"frame":i,"status":"insufficient interior support","weight":0.})
                continue
            detail = float(np.abs(cv2.Laplacian(gray,cv2.CV_32F))[inner].mean())
            blur = float(np.clip(1-detail/sharpness_threshold,0,1))
            small = float(np.clip((target_detail_px-size)/(target_detail_px-min_detail_px),0,1))
            # Both weak detail and size can suggest review, but not prove a defect.
            weight = max(blur,small)
            if weight<.1:
                weight=0.
            if weight:
                out[i].copy_(torch.from_numpy(m*weight))
            records.append({"frame":i,"size_px":size,"local_detail":detail,
                            "weight":weight,"status":"review suggested" if weight else "no heuristic trigger"})
        any_proposal = any(r["weight"]>0 for r in records)
        return out,json.dumps({"frames":records,"requires_review":True,
                               "note":"Heuristic only; no anatomy, identity or semantic validation."},
                              allow_nan=False),any_proposal


NODE_CLASS_MAPPINGS = {"PoroshRegionQuality":PoroshRegionQuality}
NODE_DISPLAY_NAME_MAPPINGS = {"PoroshRegionQuality":"Region Quality Plan"}
