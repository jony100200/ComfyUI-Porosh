"""KS temporal character region tools. No extra model dependencies."""
import math
import torch
import torch.nn.functional as F
from .tracked import plan_boxes

# All coordinates are source pixels; a fixed crop over a clip preserves motion.
def resize(x, h, w, mode="bilinear"):
    return F.interpolate(x, size=(h,w), mode=mode, align_corners=False)

def validate(images, mask):
    if images.ndim != 4 or images.shape[-1] != 3 or not images.is_floating_point():
        raise ValueError("Expected floating BHWC RGB IMAGE")
    n,h,w,_ = images.shape
    if n < 1 or h < 1 or w < 1: raise ValueError("Empty video")
    if mask.ndim == 2: mask=mask.unsqueeze(0)
    if mask.ndim != 3 or tuple(mask.shape[1:]) != (h,w) or mask.shape[0] not in (1,n):
        raise ValueError("Mask must be BHW, same dimensions, with one or N frames")
    if not torch.isfinite(mask).all(): raise ValueError("Non-finite mask")
    return mask.to(device=images.device,dtype=torch.float32).clamp(0,1).expand(n,-1,-1)

def budget(n,h,w,c):
    if n*h*w*c*4 > 768*1024**2:
        raise ValueError("Region batch exceeds 768 MiB float32 buffer; shorten clip or reduce resolution")

class KSVideoManualRegion:
    CATEGORY="KS/Video Detail"
    RETURN_TYPES=("MASK",)
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"images":("IMAGE",),**{k:("FLOAT",{"default":v,"min":0.0,"max":1.0,"step":0.01}) for k,v in [("left",.25),("top",.05),("right",.75),("bottom",.95)]}}}
    def run(self,images,left,top,right,bottom):
        n,h,w,_=images.shape
        x0,y0=int(left*w),int(top*h)
        x1,y1=math.ceil(right*w),math.ceil(bottom*h)
        if x1<=x0 or y1<=y0: raise ValueError("Invalid region")
        m=torch.zeros((1,h,w),device=images.device,dtype=torch.float32)
        m[:,y0:y1,x0:x1]=1
        return (m,)

class KSVideoCharacterCrop:
    CATEGORY="KS/Video Detail"
    RETURN_TYPES=("IMAGE","MASK","KS_VIDEO_REGION","STRING","INT","INT","INT")
    RETURN_NAMES=("crop","crop_mask","region","report","width","height","frames")
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"images":("IMAGE",),"mask":("MASK",),"long_side":("INT",{"default":512,"min":128,"max":1536,"step":32}),"context":("FLOAT",{"default":0.15,"min":0,"max":1,"step":.05})},"optional":{"crop_mode":(["fixed","tracked","adaptive"],{"default":"fixed","tooltip":"Use one shot and externally tracked masks. Adaptive keeps small subjects at a consistent working resolution."})}}
    def run(self,images,mask,long_side,context,crop_mode="fixed"):
        m=validate(images,mask)
        n,h,w,_=images.shape
        if crop_mode != "fixed":
            return self._moving(images,m,long_side,context,crop_mode)
        # A fixed union box avoids crop wobble. Split shots if the actor traverses the frame.
        static=m.stride(0)==0
        if not static and m.device.type=="cuda":
            # Validated masks are finite. Max then threshold is equivalent to
            # threshold then any, without a BHW boolean temporary or N launches.
            support=m.amax(dim=0)>.1
        else:
            support=m[0]>.1
            if not static:
                for i in range(1,n):
                    support.logical_or_(m[i]>.1)
        yy=torch.where(support.any(dim=1))[0]
        xx=torch.where(support.any(dim=0))[0]
        if not yy.numel(): raise ValueError("No foreground mask; select or track character first")
        y0,y1=int(yy[0]),int(yy[-1])+1
        x0,x1=int(xx[0]),int(xx[-1])+1
        pad=math.ceil(max(y1-y0,x1-x0)*context)
        x0,x1=max(0,x0-pad),min(w,x1+pad)
        y0,y1=max(0,y0-pad),min(h,y1+pad)
        ch,cw=y1-y0,x1-x0
        scale=long_side/max(ch,cw)
        rh,rw=max(1,round(ch*scale)),max(1,round(cw*scale))
        oh,ow=math.ceil(rh/32)*32,math.ceil(rw/32)*32
        py,px=(oh-rh)//2,(ow-rw)//2
        padding=(px,ow-rw-px,py,oh-rh-py)
        budget(n,oh,ow,3)
        crops=torch.empty((n,oh,ow,3),device=images.device,dtype=images.dtype)
        masks=torch.empty((n,oh,ow),device=images.device,dtype=torch.float32)
        for i in range(n):
            rgb=images[i:i+1,y0:y1,x0:x1].permute(0,3,1,2).float()
            crops[i]=F.pad(resize(rgb,rh,rw),padding,mode="replicate")[0].permute(1,2,0)
            if not static or i==0:
                a=m[i:i+1,None,y0:y1,x0:x1]
                masks[i]=F.pad(resize(a,rh,rw),padding)[0,0]
            else:
                masks[i].copy_(masks[0])
        region={"shape":(n,h,w,3),"box":(x0,y0,x1,y1),"content":(px,py,rw,rh),"canvas":(oh,ow),"mask":m}
        report=f"{n} frames; source {w}x{h}; region {cw}x{ch}; crop {ow}x{oh}; area {cw*ch/(w*h):.1%}"
        return crops,masks,region,report,ow,oh,n

    def _moving(self,images,m,long_side,context,mode):
        n,h,w,_=images.shape
        if not 128 <= long_side <= 1536:
            raise ValueError("Working long side must be 128..1536")
        boxes,missing=plan_boxes(m,context,mode)
        side=math.ceil(long_side/32)*32
        # Bound combined RGB and mask output, not merely one buffer.
        budget(n,side,side,4)
        crops=torch.empty((n,side,side,3),device=images.device,dtype=images.dtype)
        masks=torch.empty((n,side,side),device=images.device,dtype=torch.float32)
        contents=[]
        for i,(x0,y0,x1,y1) in enumerate(boxes):
            ch,cw=y1-y0,x1-x0
            scale=side/max(ch,cw)
            rh,rw=max(1,round(ch*scale)),max(1,round(cw*scale))
            py,px=(side-rh)//2,(side-rw)//2
            padding=(px,side-rw-px,py,side-rh-py)
            rgb=images[i:i+1,y0:y1,x0:x1].permute(0,3,1,2).float()
            crops[i]=F.pad(resize(rgb,rh,rw),padding,mode="replicate")[0].permute(1,2,0)
            masks[i]=F.pad(resize(m[i:i+1,None,y0:y1,x0:x1],rh,rw),padding)[0,0]
            contents.append((px,py,rw,rh))
        region={"shape":(n,h,w,3),"boxes":boxes,"contents":tuple(contents),
                "canvas":(side,side),"mask":m}
        report=f"{n} frames; {mode} crop {side}x{side}; {missing} missing masks; review before repair"
        return crops,masks,region,report,side,side,n

class KSVideoCharacterStitch:
    CATEGORY="KS/Video Detail"
    RETURN_TYPES=("IMAGE",)
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"original":("IMAGE",),"candidate":("IMAGE",),"region":("KS_VIDEO_REGION",),"strength":("FLOAT",{"default":.65,"min":0,"max":1,"step":.05}),"feather":("INT",{"default":8,"min":0,"max":64,"step":2})}}
    def run(self,original,candidate,region,strength,feather):
        if tuple(original.shape)!=region["shape"]: raise ValueError("Original video shape changed")
        n,h,w,_=original.shape
        oh,ow=region["canvas"]
        if tuple(candidate.shape)!=(n,oh,ow,3): raise ValueError("Candidate frame count or crop canvas changed; do not interpolate frames")
        if strength==0:return (original,)
        budget(n,h,w,3)
        moving="boxes" in region
        if moving and (len(region["boxes"])!=n or len(region["contents"])!=n):
            raise ValueError("Invalid per-frame crop metadata")
        out=original.clone()
        m=region["mask"]
        static=m.stride(0)==0 and not moving
        a=None
        for i in range(n):
            x0,y0,x1,y1=region["boxes"][i] if moving else region["box"]
            px,py,rw,rh=region["contents"][i] if moving else region["content"]
            if not (0<=x0<x1<=w and 0<=y0<y1<=h and 0<=px<px+rw<=ow and 0<=py<py+rh<=oh):
                raise ValueError("Invalid crop geometry")
            raw=candidate[i:i+1,py:py+rh,px:px+rw].to(original.device,torch.float32)
            if not torch.isfinite(raw).all(): raise ValueError("Non-finite candidate frame")
            repaired=resize(raw.permute(0,3,1,2),y1-y0,x1-x0)[0].permute(1,2,0).clamp(0,1)
            if not static or a is None:
                a=m[i:i+1,None,y0:y1,x0:x1]
                if feather:
                    k=2*feather+1
                    a=a*F.avg_pool2d(a,k,stride=1,padding=feather,count_include_pad=True)
                a=a[0,0,:,:,None]*strength
            src=original[i,y0:y1,x0:x1]
            out[i,y0:y1,x0:x1]=torch.where(a>0,src*(1-a)+repaired*a,src)
        return (out,)

NODE_CLASS_MAPPINGS={c.__name__:c for c in (KSVideoManualRegion,KSVideoCharacterCrop,KSVideoCharacterStitch)}
NODE_DISPLAY_NAME_MAPPINGS={"KSVideoManualRegion":"KS Video Manual Region","KSVideoCharacterCrop":"KS Video Character Crop","KSVideoCharacterStitch":"KS Video Character Stitch"}
