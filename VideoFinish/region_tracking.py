"""Model-free, single-shot region tracking with conservative rejection."""
from __future__ import annotations

import json
import math

import cv2
import numpy as np
import torch

MASK_BYTES = 256 * 1024**2


def _gray(frame: torch.Tensor, size: tuple[int, int]) -> np.ndarray:
    a = frame.detach().to(device="cpu", dtype=torch.float32).numpy()
    if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError("Expected finite RGB in [0, 1]")
    gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    return np.rint(cv2.resize(gray, size, interpolation=cv2.INTER_AREA)*255).astype(np.uint8)


def _step(previous: np.ndarray, current: np.ndarray, mask: np.ndarray):
    # A cut is a conservative stop, never permission to repair a new subject.
    if np.mean(cv2.absdiff(previous, current)) > 80:
        return None, "possible cut", 0.
    points = cv2.goodFeaturesToTrack(previous, 96, .01, 4,
                                    mask=np.uint8(mask > .5)*255)
    if points is None or len(points) < 6:
        return None, "insufficient texture", 0.
    opts = dict(winSize=(21,21), maxLevel=3)
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **opts)
    if nxt is None or ok is None:
        return None, "no correspondence", 0.
    finite = np.isfinite(nxt).all(axis=(1,2)) & (ok[:,0] != 0)
    src, dst = points[finite], nxt[finite]
    if len(src) < 6:
        return None, "insufficient correspondence", 0.
    back, valid, _ = cv2.calcOpticalFlowPyrLK(current, previous, dst, None, **opts)
    if back is None or valid is None:
        return None, "reverse tracking failed", 0.
    good = (valid[:,0] != 0) & (np.linalg.norm(back-src, axis=2)[:,0] <= 1.5)
    src, dst = src[good], dst[good]
    if len(src) < 6:
        return None, "forward-backward check failed", 0.
    affine, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                               ransacReprojThreshold=2.)
    if affine is None or inliers is None or not np.isfinite(affine).all():
        return None, "geometry fit failed", 0.
    confidence = float(inliers.sum()/len(points))
    scale = float(np.hypot(affine[0,0], affine[1,0]))
    if confidence < .55 or not .8 <= scale <= 1.25:
        return None, "unreliable geometry", confidence
    h,w = previous.shape
    warped = cv2.warpAffine(mask, affine, (w,h), flags=cv2.INTER_LINEAR)
    area = np.count_nonzero(warped > .5)
    if area < 16 or area < .7*np.count_nonzero(mask > .5)*scale**2:
        return None, "region leaves frame", confidence
    predicted = cv2.warpAffine(previous, affine, (w,h), flags=cv2.INTER_LINEAR)
    interior = cv2.erode(np.uint8(warped > .7), np.ones((3,3),np.uint8)) != 0
    if not interior.any() or float(cv2.absdiff(predicted,current)[interior].mean()) > 32:
        return None, "appearance mismatch", confidence
    return (warped, affine), "tracked", confidence


def track(images: torch.Tensor, seed: torch.Tensor, preview_side: int):
    if images.ndim != 4 or images.shape[-1] != 3 or not images.is_floating_point():
        raise ValueError("Expected BHWC RGB")
    n,h,w,_ = images.shape
    if n < 1 or min(h,w) < 16 or n > 900 or n*h*w*4 > MASK_BYTES:
        raise ValueError("Clip exceeds tracking limits; use shorter segments")
    if not 128 <= preview_side <= 640:
        raise ValueError("Preview side must be 128..640")
    if seed.ndim == 3 and seed.shape[0] == 1:
        seed = seed[0]
    if tuple(seed.shape) != (h,w) or not seed.is_floating_point():
        raise ValueError("Provide a single first-frame mask")
    a = seed.detach().to(device="cpu", dtype=torch.float32).numpy()
    if not np.isfinite(a).all() or a.min()<0 or a.max()>1 or not (a>.5).any():
        raise ValueError("Invalid or empty seed mask")
    ratio = min(1., preview_side/max(h,w))
    pw,ph = max(1,round(w*ratio)),max(1,round(h*ratio))
    if min(pw,ph)<16:
        raise ValueError("Tracking preview is too narrow")
    size = (pw,ph)
    mask = cv2.resize(a,size,interpolation=cv2.INTER_AREA)
    if np.count_nonzero(mask>.5)<16:
        raise ValueError("Region too small at tracking resolution")
    out = torch.zeros((n,h,w),dtype=torch.float32)
    out[0].copy_(torch.from_numpy(a))
    previous = _gray(images[0],size)
    transform = np.eye(3,dtype=np.float64)
    # Warp the original seed, not the repeatedly resampled mask.
    s = np.diag([pw/w,ph/h,1.])
    inverse = np.linalg.inv(s)
    records = [{"frame":0,"status":"seed","confidence":1.}]
    lost = False
    for i in range(1,n):
        if lost:
            records.append({"frame":i,"status":"reseed required","confidence":0.})
            continue
        current = _gray(images[i],size)
        result,status,confidence = _step(previous,current,mask)
        records.append({"frame":i,"status":status,"confidence":confidence})
        if result is None:
            lost = True
            continue
        mask, affine = result
        transform = np.vstack((affine,[0.,0.,1.])) @ transform
        full = (inverse @ transform @ s)[:2]
        mapped = cv2.warpAffine(a,full,(w,h),flags=cv2.INTER_LINEAR)
        out[i].copy_(torch.from_numpy(mapped))
        previous = current
    return out, json.dumps({"frames":records,"requires_review":True,
                            "note":"One shot, approximate rigid-region tracking; zero masks after loss."})


class PoroshTrackRegion:
    CATEGORY = "Porosh/01 Regions"
    RETURN_TYPES = ("MASK","STRING")
    RETURN_NAMES = ("tracked_mask","report")
    FUNCTION = "run"
    DESCRIPTION = "Track a selected first-frame region. Stops rather than guessing after tracking loss."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"images":("IMAGE",),"seed_mask":("MASK",),
                            "preview_side":("INT",{"default":512,"min":128,"max":640,"step":32})}}

    def run(self,images,seed_mask,preview_side):
        return track(images,seed_mask,preview_side)


NODE_CLASS_MAPPINGS = {"PoroshTrackRegion":PoroshTrackRegion}
NODE_DISPLAY_NAME_MAPPINGS = {"PoroshTrackRegion":"Track Region (CPU)"}
