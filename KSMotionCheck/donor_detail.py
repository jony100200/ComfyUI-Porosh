"""Bounded float-domain transfer of detail from an explicitly aligned donor.

No synthesis, geometric warping, or identity inference. The coarse agreement
screen rejects obvious mismatches but cannot prove alignment or semantics.
"""
from __future__ import annotations

import cv2
import numpy as np


def donor_luminance(base: np.ndarray, donor: np.ndarray, mask: np.ndarray | None, radius: float):
    """Validate and return reusable luma planes; no unnecessary restoration."""
    if base.shape != donor.shape or base.ndim != 3 or base.shape[-1] != 3:
        raise ValueError("Detail donor must match output RGB geometry exactly")
    if base.shape[0]*base.shape[1] > 4_194_304:
        raise ValueError("Detail transfer exceeds 4 Mi-pixel per-frame limit")
    if not all(np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1 for x in (base,donor)):
        raise ValueError("Detail transfer requires finite RGB in [0,1]")
    if mask is not None:
        if mask.shape != base.shape[:2] or not np.isfinite(mask).all() or mask.min()<0 or mask.max()>1:
            raise ValueError("Invalid detail-transfer mask")
        active=mask>.5
        if not active.any():
            if not np.any(mask>0):
                return None
            raise ValueError("Detail transfer needs a reliable mask interior")
    else:
        active=None
    a=cv2.cvtColor(base,cv2.COLOR_RGB2GRAY)
    d=cv2.cvtColor(donor,cv2.COLOR_RGB2GRAY)
    # Coarse luminance screen is deliberately conservative; never auto-align.
    al=cv2.GaussianBlur(a,(0,0),max(3.,radius*2))
    dl=cv2.GaussianBlur(d,(0,0),max(3.,radius*2))
    diff=np.abs(al-dl)
    if active is not None:
        diff=diff[active]
    if float(diff.mean())>.10 or float(np.mean(diff>.20))>.10:
        raise ValueError("Donor coarse appearance mismatch; use an aligned matching frame")
    return a,d

def restore_detail(base: np.ndarray, donor: np.ndarray, mask: np.ndarray | None,
                   amount: float, radius: float, threshold: float, limit: float) -> np.ndarray:
    planes=donor_luminance(base,donor,mask,radius)
    if planes is None or not amount:return base
    a,d=planes
    residual=d-cv2.GaussianBlur(d,(0,0),radius)
    residual-=a-cv2.GaussianBlur(a,(0,0),radius)
    residual=np.sign(residual)*np.maximum(np.abs(residual)-threshold,0)
    np.clip(residual*amount,-limit,limit,out=residual)
    if mask is not None:
        residual*=mask
    out=np.clip(base+residual[...,None],0,1)
    if mask is not None:
        np.copyto(out,base,where=mask[...,None]==0)
    return out
