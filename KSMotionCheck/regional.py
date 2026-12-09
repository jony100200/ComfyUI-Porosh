"""Deterministic regional processing. No trained weights. CPU only."""
import cv2
import numpy as np
import torch
import math
from .donor_detail import restore_detail

def check(images):
    if images.ndim!=4 or images.shape[-1]!=3 or not images.is_floating_point() or min(images.shape[:3])<1:
        raise ValueError("Expected nonempty floating BHWC RGB")
    n,h,w,_=images.shape
    return n,h,w

def bounded(n,h,w,c=3):
    if n*h*w*c*4>768*1024**2:
        raise ValueError("Output exceeds 768 MiB float32 budget; batch shorter intervals with VHS")

def frame(x):
    a=x.detach().to("cpu",torch.float32).numpy()
    if not np.isfinite(a).all(): raise ValueError("Non-finite frame")
    return a

def mask_frame(mask,i,n,h,w):
    if mask is None: return np.ones((h,w),np.float32)
    if mask.ndim==2: mask=mask.unsqueeze(0)
    if mask.ndim!=3 or tuple(mask.shape[1:])!=(h,w) or mask.shape[0] not in (1,n):
        raise ValueError("Expected aligned BHW mask with 1 or N frames")
    return np.clip(frame(mask[0 if mask.shape[0]==1 else i]),0,1)

def sharpen(rgb,amount=.35,radius=1.,threshold=.012,limit=.045):
    # Add a bounded luminance residual, not RGB channel-specific ringing.
    y=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    d=y-cv2.GaussianBlur(y,(0,0),radius)
    d=np.sign(d)*np.maximum(np.abs(d)-threshold,0)
    d=np.clip(d*amount,-limit,limit)
    result=rgb+d[...,None]
    return np.clip(result,0,1,out=result)

class KSDeterministicEnhance:
    CATEGORY="KS/Video Detail"
    DESCRIPTION="Bounded sharpening, or transfer existing detail from a matching aligned donor. Never reconstructs missing geometry."
    RETURN_TYPES=("IMAGE",)
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"images":("IMAGE",),"scale":("INT",{"default":1,"min":1,"max":2}),"amount":("FLOAT",{"default":.35,"min":0,"max":1,"step":.05}),"radius":("FLOAT",{"default":1.,"min":.5,"max":3.,"step":.1}),"threshold":("FLOAT",{"default":.012,"min":0,"max":.1,"step":.001}),"max_delta":("FLOAT",{"default":.045,"min":0,"max":.15,"step":.005})},"optional":{"mask":("MASK",),"aligned_donor":("IMAGE",{"tooltip":"Optional matching pre-enhancement frames at output resolution; exact alignment required. Transfers detail instead of sharpening."})}}
    def run(self,images,scale,amount,radius,threshold,max_delta,mask=None,aligned_donor=None):
        n,h,w=check(images)
        if scale not in (1,2) or not all(math.isfinite(v) and lo<=v<=hi for v,lo,hi in ((amount,0,1),(radius,.5,3),(threshold,0,.1),(max_delta,0,.15))):
            raise ValueError("Invalid enhancement parameters")
        if aligned_donor is not None:
            if check(aligned_donor)!=(n,h*scale,w*scale):
                raise ValueError("Donor must contain one matching frame per output frame at output resolution")
            if h*w*scale*scale>4_194_304:
                raise ValueError("Detail transfer exceeds per-frame limit")
        if scale==1 and (amount==0 or max_delta==0):return (images,)
        bounded(n,h*scale,w*scale)
        out=torch.empty((n,h*scale,w*scale,3),dtype=images.dtype,device="cpu")
        static=mask is not None and (mask.ndim==2 or (mask.ndim==3 and mask.shape[0]==1))
        m=None
        for i in range(n):
            a=frame(images[i])
            if mask is not None and (not static or i==0):
                m=mask_frame(mask,i,n,h,w)
                if scale!=1:m=cv2.resize(m,(w*scale,h*scale),interpolation=cv2.INTER_LINEAR)
            if scale!=1:
                a=cv2.resize(a,(w*scale,h*scale),interpolation=cv2.INTER_LANCZOS4)
                np.clip(a,0,1,out=a)
            if aligned_donor is not None:
                b=restore_detail(a,frame(aligned_donor[i]),m,amount,radius,threshold,max_delta)
            else:
                b=sharpen(a,amount,radius,threshold,max_delta)
            if m is not None and aligned_donor is None:
                b-=a
                b*=m[...,None]
                b+=a
                np.copyto(b,a,where=m[...,None]<=0)
            out[i]=torch.from_numpy(b)
        return (out,)

class KSAdaptiveRegion:
    CATEGORY="KS/Video Detail"
    RETURN_TYPES=("MASK","STRING")
    RETURN_NAMES=("weighted_mask","report")
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"images":("IMAGE",),"mask":("MASK",),"full_below_px":("INT",{"default":100,"min":8,"max":2048}),"zero_above_px":("INT",{"default":240,"min":9,"max":4096}),"smoothing":("FLOAT",{"default":.5,"min":0,"max":.95,"step":.05})}}
    def run(self,images,mask,full_below_px,zero_above_px,smoothing):
        import json
        n,h,w=check(images)
        if zero_above_px<=full_below_px:raise ValueError("zero_above_px must exceed full_below_px")
        bounded(n,h,w,1)
        out=torch.empty((n,h,w),dtype=torch.float32)
        weights=[]; prev=None
        static=mask.ndim==2 or (mask.ndim==3 and mask.shape[0]==1)
        size=0
        for i in range(n):
            if not static or i==0:
                m=mask_frame(mask,i,n,h,w)
                support=m>.1
                yy=np.flatnonzero(support.any(axis=1))
                xx=np.flatnonzero(support.any(axis=0))
                size=min(yy[-1]-yy[0]+1,xx[-1]-xx[0]+1) if yy.size else 0
            if not size:
                out[i].zero_();weights.append(0.);prev=None;continue
            a=float(np.clip((zero_above_px-size)/(zero_above_px-full_below_px),0,1))
            a=a*a*(3-2*a)
            a=a if prev is None else smoothing*prev+(1-smoothing)*a
            if size>=zero_above_px:a=0.
            out[i]=torch.from_numpy(m*a);weights.append(a);prev=a
        return out,json.dumps({"weights":weights,"note":"One tracked subject mask at a time; size fade only, not defect detection or compute skipping."})

class KSReviewedRepairGate:
    CATEGORY="KS/Video Detail"
    RETURN_TYPES=("IMAGE",)
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"original":("IMAGE",),"apply_reviewed_repair":("BOOLEAN",{"default":False})},"optional":{"candidate":("IMAGE",{"lazy":True})}}
    def check_lazy_status(self,original,apply_reviewed_repair,candidate=None):
        return ["candidate"] if apply_reviewed_repair and candidate is None else []
    def run(self,original,apply_reviewed_repair,candidate=None):
        if not apply_reviewed_repair:return (original,)
        if candidate is None or candidate.shape!=original.shape:raise ValueError("Reviewed candidate must match original video dimensions and frames")
        return (candidate,)
