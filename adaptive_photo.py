"""Porosh still-image adaptive finishing planner. No learned model loads.
All semantic evidence is explicit or supplied by a detector. Unknown != absent.
No destructive text correction, automatic skin-tone targets, or invented detail.
"""
import json, time, math
import numpy as np
import cv2
import torch

def plan(rgb, face, proposal, profile, text_policy, expected_text="", allow_exposure=False):
    t=time.perf_counter()
    if rgb.ndim!=3 or rgb.shape[-1]!=3 or not 0<rgb.shape[0]*rgb.shape[1]<=4194304:
        raise ValueError("Single RGB image within 4 Mi pixels required")
    if rgb.dtype!=np.float32 or not np.isfinite(rgb).all() or rgb.min()<0 or rgb.max()>1:
        raise ValueError("Finite float32 RGB in [0,1] required")
    h,w=rgb.shape[:2]
    def mask(x):
        if x is None:return np.zeros((h,w),np.float32)
        if x.shape!=(h,w) or not np.isfinite(x).all() or x.min()<0 or x.max()>1:raise ValueError("Aligned mask required")
        return x.astype(np.float32,copy=False)
    f=mask(face); proposed=mask(proposal)
    protect=profile in ("graphics","illustration") or text_policy!="confirmed_no_text" or bool(expected_text.strip())
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    small=cv2.resize(gray,(min(w,384),min(h,384)),interpolation=cv2.INTER_AREA) if max(w,h)>384 else gray
    p01,p50,p95,p99=map(float,np.percentile(small,[1,50,95,99]))
    detail=float(np.abs(cv2.Laplacian(small,cv2.CV_32F)).mean())
    result=np.zeros((h,w),np.float32)
    regions=[]
    # Local face proposals are advisory: size alone does not justify changing a face.
    n,labels,stats,_=cv2.connectedComponentsWithStats((f>.5).astype(np.uint8),8)
    for i in range(1,n):
        x,y,bw,bh,area=map(int,stats[i])
        m=labels[y:y+bh,x:x+bw]==i
        if min(bw,bh)<24 or area<200:
            regions.append({"box":[x,y,bw,bh],"status":"tiny face; review","applied":False});continue
        inner=cv2.erode(m.astype(np.uint8),np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
        lap=np.abs(cv2.Laplacian(gray[y:y+bh,x:x+bw],cv2.CV_32F))
        d=float(lap[inner].mean()) if inner.any() else 1.
        eligible=not protect and profile=="natural_photo" and d<.012 and float(proposed[y:y+bh,x:x+bw][m].max(initial=0))>.1
        if eligible:
            # Keep edits within detected face. Feather inward, never cross bbox.
            weight=cv2.GaussianBlur(m.astype(np.float32),(0,0),1.5)*m
            result[y:y+bh,x:x+bw]=np.maximum(result[y:y+bh,x:x+bw],weight)
        regions.append({"box":[x,y,bw,bh],"detail":d,"status":"bounded local detail" if eligible else "preserve or review","applied":bool(eligible)})
    recipe=[]
    if allow_exposure and not protect and profile=="natural_photo" and .015<p50<.12 and .12<p95<.55 and p99<.9:
        # Conservative, explicit opt-in; never force a cinematic scene brighter.
        ev=min(.25,max(0.,math.log2(.12/p50)))
        if ev>.05:recipe.append({"op":"adjust","exposure":round(ev,3),"strength":1.})
    ys,xs=np.where(result>.05)
    fraction=0.
    if len(xs):
        fraction=(min(w,int(xs.max())+33)-max(0,int(xs.min())-32))*(min(h,int(ys.max())+33)-max(0,int(ys.min())-32))/(h*w)
    sr=bool(len(xs) and fraction<=.45)
    # Do not use the expensive regional SR branch if bbox/context is too big.
    report={"face_detector":"supplied mask" if face is not None else "not available",
        "faces_detected":n-1 if face is not None else None,"face_regions":regions,
        "face_detail_requested":bool(result.any()),"regional_sr_requested":sr,
        "regional_context_fraction":fraction,"text_status":"expected/protected; OCR not qualified" if protect else "operator confirmed no text; not OCR verified",
        "text_repair":"requires reviewed cleaned background and correctly shaped text patch",
        "skin":"preserve; no automatic skin-tone target or anatomy correction",
        "color":"bounded exposure adjustment" if recipe else "preserve; no reliable color reference",
        "environment":"preserve; scene/style intent not inferred from sharpness alone",
        "metrics":{"luma_p01":p01,"luma_p50":p50,"luma_p95":p95,"luma_p99":p99,"preview_detail":detail},
        "profile":profile,"elapsed_seconds":time.perf_counter()-t,
        "note":"Heuristic evidence, not semantic or identity verification. No synthetic detail."}
    return result,json.dumps({"version":1,"ops":recipe}),bool(result.any()),sr,json.dumps(report,allow_nan=False)

class PoroshAutoPhotoPlan:
    CATEGORY="Porosh/05 Photo Studio"
    DESCRIPTION="Conservative still-image assessment. Uses explicit detector mask and Porosh region proposal. Unknown text is protected. No model loading."
    RETURN_TYPES=("MASK","STRING","BOOLEAN","BOOLEAN","STRING")
    RETURN_NAMES=("repair_mask","recipe","needs_detail","needs_regional_sr","report")
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"image":("IMAGE",),"profile":(["preserve","natural_photo","graphics","illustration"],),
            "text_policy":(["unknown_protect","expected_protect","confirmed_no_text"],),
            "expected_text":("STRING",{"default":"","multiline":True}),
            "allow_exposure":("BOOLEAN",{"default":False})},
            "optional":{"face_mask":("MASK",),"face_proposal":("MASK",)}}
    def run(self,image,profile,text_policy,expected_text,allow_exposure,face_mask=None,face_proposal=None):
        if image.ndim!=4 or image.shape[0]!=1 or image.shape[-1]!=3 or not image.is_floating_point():raise ValueError("Single RGB still required")
        def arr(m):
            if m is None:return None
            if m.ndim!=3 or m.shape[0]!=1:raise ValueError("Single BHW mask required")
            return m[0].detach().to("cpu",torch.float32).numpy()
        rgb=image[0].detach().to("cpu",torch.float32).numpy()
        a,b,c,d,e=plan(rgb,arr(face_mask),arr(face_proposal),profile,text_policy,expected_text,allow_exposure)
        return torch.from_numpy(a)[None],b,c,d,e

NODE_CLASS_MAPPINGS={"PoroshAutoPhotoPlan":PoroshAutoPhotoPlan}
NODE_DISPLAY_NAME_MAPPINGS={"PoroshAutoPhotoPlan":"Adaptive Photo Plan (CPU)"}
