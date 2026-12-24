"""Native portrait nodes, thin wrappers around the shared CPU functions."""
import json
from ..AlphaStudio.alpha_nodes import _rgb,_opacity,_outputs
from ..KSMotionCheck.regional import frame
import torch
from .portrait_core import PROFILES,detail,tone,retouch
import numpy as np

def _mask_at(value,i,n,h,w):
    if value.ndim==2:value=value[None]
    if value.ndim!=3 or value.shape[0] not in (1,n) or tuple(value.shape[1:])!=(h,w):
        raise ValueError("Mask must match image geometry and contain one or N frames")
    a=frame(value[0 if value.shape[0]==1 else i])
    if a.min()<0 or a.max()>1:raise ValueError("Mask values must be in [0,1]")
    return a

def _finish_batch(image,selection,foreground_opacity,process,donor=None,reference=None):
    if image.ndim!=4 or image.shape[-1] not in (3,4) or not image.is_floating_point():
        raise ValueError("Expected floating BHWC RGB/RGBA")
    n,h,w,c=image.shape
    # RGB, RGBA and opacity outputs together use eight float32 values per pixel.
    if not 1<=n<=900 or not 0<h*w<=4194304 or n*h*w*32>768*1024**2:
        raise ValueError("Clip exceeds finishing budget; process shorter segments")
    if donor is not None and (donor.ndim!=4 or donor.shape[-1] not in (3,4) or tuple(donor.shape[:3])!=(n,h,w) or not donor.is_floating_point()):
        raise ValueError("Donor must contain one explicitly aligned image per source frame; no donor repetition")
    rgba=torch.empty((n,h,w,4),dtype=torch.float32,device="cpu")
    reports=[]
    for i in range(n):
        rgb=frame(image[i,...,:3])
        a=_mask_at(foreground_opacity,i,n,h,w) if foreground_opacity is not None else (frame(image[i,...,3]) if c==4 else np.ones((h,w),np.float32))
        m=_mask_at(selection,i,n,h,w)
        if rgb.min()<0 or rgb.max()>1 or a.min()<0 or a.max()>1:
            raise ValueError("Image and opacity must be in [0,1]")
        d=None if donor is None else frame(donor[i,...,:3])
        ref=None if reference is None else _mask_at(reference,i,n,h,w)
        if not m.any():
            out,report=rgb,{"status":"unchanged","reason":"empty or lost region"}
        else:
            out,report=process(rgb,m,d,ref)
        rgba[i,...,:3].copy_(torch.from_numpy(np.ascontiguousarray(out)))
        rgba[i,...,3].copy_(torch.from_numpy(np.ascontiguousarray(a)))
        reports.append({"frame":i,**report})
    report=reports[0].copy() if n==1 else {"mode":"frame-wise finishing","frames":reports,"requires_temporal_review":True}
    return rgba[...,:3],rgba[...,3],rgba,json.dumps(report,allow_nan=False)

class PoroshPortraitFinish:
    CATEGORY="Porosh/05 Photo Studio"
    DESCRIPTION="Restore detail from aligned donor, or perform explicitly selected tone retouch, dodge/burn and synthetic microtexture. White mask = edit. Works on stills or aligned clips. No model."
    RETURN_TYPES=("IMAGE","MASK","IMAGE","STRING")
    RETURN_NAMES=("rgb","foreground_opacity","rgba","report")
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"image":("IMAGE",),"selection":("MASK",),
            "mode":(["restore_detail","soften_tone","dodge","burn","local_contrast","microtexture"],),
            "profile":([*PROFILES,"auto"],),
            "strength":("FLOAT",{"default":.3,"min":0.,"max":1.,"step":.05}),
            "radius":("FLOAT",{"default":3.,"min":.5,"max":16.,"step":.5}),
            "seed":("INT",{"default":0,"min":0,"max":2**32-1})},
            "optional":{"donor":("IMAGE",),"foreground_opacity":("MASK",),"detail_channels":(["luminance","rgb"],),"detail_limit":("FLOAT",{"default":.06,"min":.001,"max":.15,"step":.005,"tooltip":"Maximum per-channel correction. Higher values require a closely aligned donor and review."})}}
    def run(self,image,selection,mode,profile,strength,radius,seed,donor=None,foreground_opacity=None,detail_channels="luminance",detail_limit=.06):
        if mode=="microtexture" and image.shape[0]>1:
            raise ValueError("Invented microtexture is still-image only; use aligned donor detail for video")
        def process(rgb,m,d,ref):
            if mode=="restore_detail":
                return detail(rgb,m,d,profile,strength,limit=detail_limit,channels=detail_channels)
            return retouch(rgb,m,mode,strength,radius,seed)
        return _finish_batch(image,selection,foreground_opacity,process,donor=donor if mode=="restore_detail" else None)

def inputs(image,selection,foreground_opacity):
    if image.ndim==4 and image.shape[-1]==4 and image.shape[0]==1:
        embedded=image[...,3];image=image[...,:3]
    else:embedded=None
    rgb=_rgb(image)
    opacity=foreground_opacity if foreground_opacity is not None else embedded
    a=np.ones(rgb.shape[:2],np.float32) if opacity is None else _opacity(opacity,rgb.shape[:2])
    return rgb,a,_opacity(selection,rgb.shape[:2])

class PoroshToneMatch:
    CATEGORY="Porosh/05 Photo Studio"
    DESCRIPTION="Match selected region to explicitly selected reference in same image. Low-frequency colour correction, no automatic skin guessing."
    RETURN_TYPES=PoroshPortraitFinish.RETURN_TYPES
    RETURN_NAMES=PoroshPortraitFinish.RETURN_NAMES
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"image":("IMAGE",),"selection":("MASK",),"reference":("MASK",),
            "strength":("FLOAT",{"default":.6,"min":0.,"max":1.,"step":.05}),
            "luma":("FLOAT",{"default":.35,"min":0.,"max":1.,"step":.05}),
            "radius":("FLOAT",{"default":8.,"min":.5,"max":32.,"step":.5}),
            "contrast":("BOOLEAN",{"default":False})},
            "optional":{"foreground_opacity":("MASK",)}}
    def run(self,image,selection,reference,strength,luma,radius,contrast,foreground_opacity=None):
        def process(rgb,m,d,ref):
            return tone(rgb,m,ref,strength,luma,radius,contrast)
        return _finish_batch(image,selection,foreground_opacity,process,reference=reference)

NODE_CLASS_MAPPINGS={c.__name__:c for c in (PoroshPortraitFinish,PoroshToneMatch)}
NODE_DISPLAY_NAME_MAPPINGS={"PoroshPortraitFinish":"Portrait Finish (CPU)","PoroshToneMatch":"Tone Match (CPU)"}
