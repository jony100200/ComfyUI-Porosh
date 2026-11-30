"""Conservative temporal blending of a repair residual, not of raw video."""
import cv2
import numpy as np
import torch
from .regional import check, bounded, frame, mask_frame
from .motion import gray_preview

def flow_maps(current,previous,max_side=320):
    # Map current pixels into previous frame using original footage, not generated repair.
    return preview_flow_maps(gray_preview(current,max_side),gray_preview(previous,max_side),current.shape[:2])

def preview_flow_maps(c,p,shape):
    h,w=c.shape
    fn=lambda a,b:cv2.calcOpticalFlowFarneback(a,b,None,.5,3,15,3,5,1.2,0)
    f,b=fn(c,p),fn(p,c)
    mx=f[...,0]+np.arange(w,dtype=np.float32)
    my=f[...,1]+np.arange(h,dtype=np.float32)[:,None]
    back=cv2.remap(b,mx,my,cv2.INTER_LINEAR)
    sample=cv2.remap(p,mx,my,cv2.INTER_LINEAR)
    mag=np.linalg.norm(f,axis=-1)
    err=np.linalg.norm(f+back,axis=-1)
    photo=np.abs(c.astype(np.float32)-sample.astype(np.float32))/255
    tex=cv2.GaussianBlur(np.abs(cv2.Laplacian(c,cv2.CV_32F)),(9,9),0)>2
    confidence=((mx>=0)&(mx<=w-1)&(my>=0)&(my<=h-1)&tex&
                (err<1+.10*mag)&(photo<.08)&(mag<.08*np.hypot(w,h))).astype(np.float32)
    # Suppress all history at hard cuts or wholesale appearance changes.
    if np.mean(np.abs(c.astype(np.float32)-p.astype(np.float32)))/255>.35:
        confidence.fill(0)
    H,W=shape
    f=cv2.resize(f,(W,H),interpolation=cv2.INTER_LINEAR)
    f[...,0]*=W/w;f[...,1]*=H/h
    X=f[...,0]+np.arange(W,dtype=np.float32)
    Y=f[...,1]+np.arange(H,dtype=np.float32)[:,None]
    weight=cv2.resize(confidence,(W,H),interpolation=cv2.INTER_LINEAR)
    weight*=((X>=0)&(X<=W-1)&(Y>=0)&(Y<=H-1))
    return X,Y,weight

class KSTemporalRepairBlend:
    CATEGORY="KS/Video Detail"
    RETURN_TYPES=("IMAGE",)
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"original":("IMAGE",),"candidate":("IMAGE",),"mask":("MASK",),"history_strength":("FLOAT",{"default":.25,"min":0,"max":.5,"step":.05}),"preview_max_side":("INT",{"default":320,"min":128,"max":640,"step":32}),"residual_agreement":("FLOAT",{"default":.08,"min":.01,"max":.2,"step":.01})}}
    def run(self,original,candidate,mask,history_strength,preview_max_side,residual_agreement):
        n,h,w=check(original)
        if candidate.shape!=original.shape:raise ValueError("Candidate and original must have identical frame geometry")
        bounded(n,h,w)
        out=torch.empty_like(original,device="cpu")
        previous=prev_delta=prev_mask=None
        prev_gray=None
        static=mask.ndim==2 or (mask.ndim==3 and mask.shape[0]==1)
        m=None
        for i in range(n):
            a=frame(original[i]);c=frame(candidate[i])
            if not static or i==0:m=mask_frame(mask,i,n,h,w)
            d=c-a
            gray=None
            if previous is not None and history_strength>0 and m.any() and prev_mask.any():
                gray=gray_preview(a,preview_max_side)
                if prev_gray is None:
                    prev_gray=gray_preview(previous,preview_max_side)
                x,y,conf=preview_flow_maps(gray,prev_gray,(h,w))
                prior=cv2.remap(prev_delta,x,y,cv2.INTER_LINEAR)
                pm=cv2.remap(prev_mask,x,y,cv2.INTER_LINEAR)
                agreement=np.max(np.abs(prior-d),axis=-1)<residual_agreement
                alpha=(history_strength*conf*pm*m*agreement)[...,None]
                d=d*(1-alpha)+prior*alpha
            b=d*m[...,None]
            b+=a
            np.clip(b,0,1,out=b)
            np.copyto(b,a,where=m[...,None]<=0)
            out[i]=torch.from_numpy(b)
            previous=a;prev_delta=d;prev_mask=m;prev_gray=gray
        return (out,)
