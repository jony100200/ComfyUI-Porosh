"""Clip-level review and fail-closed acceptance of an aligned repair candidate."""
from __future__ import annotations

import json
import math

import cv2
import numpy as np
import torch

from ..KSMotionCheck.regional import check, frame, bounded
from ..KSMotionCheck.motion import gray_preview
from ..KSMotionCheck.temporal import preview_flow_maps


def _mask(mask, i, n, h, w):
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim != 3 or tuple(mask.shape[1:]) != (h,w) or mask.shape[0] not in (1,n):
        raise ValueError("Expected one or N aligned BHW masks")
    value = frame(mask[0 if mask.shape[0] == 1 else i])
    if value.min() < 0 or value.max() > 1:
        raise ValueError("Expected mask opacity in [0,1]")
    return value


def review_clip(original, candidate, mask, max_edge_change=.06, max_mean_change=.20):
    n,h,w = check(original)
    if candidate.shape != original.shape or not candidate.is_floating_point():
        raise ValueError("Candidate must match original frame count and RGB geometry")
    if n > 900 or not all(math.isfinite(x) and 0<=x<=1 for x in (max_edge_change,max_mean_change)):
        raise ValueError("Invalid clip review limits")
    bounded(n,h,w)
    results=[]
    passed=True
    changed=0
    # Reuse two planar float32 buffers; avoid allocating HWC subtraction/abs arrays per frame.
    delta=np.empty((h,w),dtype=np.float32)
    scratch=np.empty_like(delta)
    for i in range(n):
        a,b=frame(original[i]),frame(candidate[i])
        if a.min()<0 or a.max()>1 or b.min()<0 or b.max()>1:
            raise ValueError("Expected source and candidate in [0,1]")
        m=_mask(mask,i,n,h,w)
        active=m>0
        np.subtract(a[...,0],b[...,0],out=delta)
        np.abs(delta,out=delta)
        for channel in (1,2):
            np.subtract(a[...,channel],b[...,channel],out=scratch)
            np.abs(scratch,out=scratch)
            np.maximum(delta,scratch,out=delta)
        outside=bool(np.any(delta[~active]>0))
        mean=float(delta[active].mean()) if active.any() else 0.
        edge=(m>0)&(m<=.25)
        boundary=float(delta[edge].mean()) if edge.any() else None
        changed+=int(np.count_nonzero(delta))
        reasons=[]
        if outside: reasons.append("outside mask changed")
        if mean>max_mean_change: reasons.append("large regional change")
        if boundary is not None and boundary>max_edge_change: reasons.append("boundary change")
        if reasons: passed=False
        results.append({"frame":i,"mean_change":mean,"boundary_change":boundary,
                        "outside_changed":outside,"flags":reasons})
    return passed, {"frames":results,"screen_passed":passed,"changed_pixels":changed,
                    "note":"Numeric integrity screen only; visual review is required."}



def review_temporal(original,candidate,mask,threshold=.035,preview_side=320):
    """Compare the edit residual along reliable motion, not raw frame differences."""
    n,h,w=check(original)
    if candidate.shape!=original.shape or not .001<=threshold<=.2 or not 128<=preview_side<=640:
        raise ValueError("Invalid temporal review inputs")
    if min(h,w)<16 or n>900:raise ValueError("Unsupported temporal review geometry")
    previous=prev_delta=prev_mask=None
    rows=[];passed=True;covered=0;unverified=0
    for i in range(n):
        a,b=frame(original[i]),frame(candidate[i])
        m=_mask(mask,i,n,h,w)
        # Use a bounded preview for both flow and residual comparison.
        gray=gray_preview(a,preview_side)
        ph,pw=gray.shape
        d=cv2.resize(b-a,(pw,ph),interpolation=cv2.INTER_AREA)
        small=cv2.resize(m,(pw,ph),interpolation=cv2.INTER_AREA)
        if previous is not None:
            row={"frame":i,"status":"no overlapping edit","coverage":0.,"residual_p90":None}
            if small.max()>0 and prev_mask.max()>0:
                x,y,conf=preview_flow_maps(gray,previous,(ph,pw))
                warped=cv2.remap(prev_delta,x,y,cv2.INTER_LINEAR)
                prior_mask=cv2.remap(prev_mask,x,y,cv2.INTER_LINEAR)
                overlap=(small>.25)&(prior_mask>.25)
                support=overlap&(conf>.65)
                # Stationary textured footage can pass; cuts, blank frames and
                # occlusion are unknown rather than a fabricated quality pass.
                if support.sum()>=16 and support.sum()>=.15*max(1,int((small>.25).sum())):
                    err=np.max(np.abs(d-warped),axis=-1)
                    p90=float(np.percentile(err[support],90))
                    bad=p90>threshold
                    row.update(status="repair flicker suspected" if bad else "consistent residual",
                               coverage=float(support.sum()/max(1,int((small>.25).sum()))),residual_p90=p90)
                    covered+=1
                    if bad:passed=False
                else:
                    row["status"]="insufficient reliable correspondence"
                    unverified+=1
            elif small.max()>0 or prev_mask.max()>0:
                row["status"]="edit starts or stops; review transition"
                unverified+=1
            rows.append(row)
        previous,prev_delta,prev_mask=gray,d,small
    return passed,{"pairs":rows,"screen_passed":passed,"verified_pairs":covered,
                   "unverified_pairs":unverified,"note":"Motion-compensated edit residual at preview resolution; does not certify identity, anatomy, or all flicker."}

class PoroshVideoRepairReview:
    CATEGORY="Porosh/03 Review"
    DESCRIPTION="Check all frames of a composited repair. Keep original unless reviewed and integrity checks pass."
    RETURN_TYPES=("IMAGE","STRING","BOOLEAN")
    RETURN_NAMES=("image","report","accepted")
    FUNCTION="run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"original":("IMAGE",),"candidate":("IMAGE",),"mask":("MASK",),
                            "approve_reviewed":("BOOLEAN",{"default":False}),
                            "max_edge_change":("FLOAT",{"default":.06,"min":0,"max":1,"step":.01}),
                            "max_mean_change":("FLOAT",{"default":.20,"min":0,"max":1,"step":.01})},
                "optional":{"check_temporal":("BOOLEAN",{"default":False}),"max_temporal_change":("FLOAT",{"default":.035,"min":.001,"max":.2,"step":.005})}}

    def run(self,original,candidate,mask,approve_reviewed,max_edge_change,max_mean_change,check_temporal=False,max_temporal_change=.035):
        passed,report=review_clip(original,candidate,mask,max_edge_change,max_mean_change)
        if check_temporal and passed:
            temporal_passed,temporal=review_temporal(original,candidate,mask,max_temporal_change)
            report["temporal"]=temporal
            passed=passed and temporal_passed
            report["screen_passed"]=passed
        accepted=bool(passed and approve_reviewed)
        report["accepted"]=accepted
        return (candidate if accepted else original),json.dumps(report,allow_nan=False),accepted


NODE_CLASS_MAPPINGS={"PoroshVideoRepairReview":PoroshVideoRepairReview}
NODE_DISPLAY_NAME_MAPPINGS={"PoroshVideoRepairReview":"Video Repair Review"}
