"""Model-agnostic, lazy 2x image restoration routing. No model loader duplication."""
from dataclasses import dataclass
import json
import math

import cv2
import numpy as np
import torch

from ..KSMotionCheck.regional import KSDeterministicEnhance, check, frame, mask_frame

MAX_SOURCE_PIXELS = 4_194_304
MODES = ("Fast", "Balanced", "Quality")


@dataclass(frozen=True)
class SRPlan:
    source: torch.Tensor
    mode: str
    box: tuple[int, int, int, int]
    mask: np.ndarray | None = None

    @property
    def needs_model(self):
        return self.mode != "Fast" and self.box != (0, 0, 0, 0)


def validate_image(image, max_pixels=MAX_SOURCE_PIXELS):
    n,h,w = check(image)
    if n != 1 or h*w > max_pixels:
        raise ValueError("One RGB image within the pixel budget is required")
    a = frame(image[0])
    if a.min()<0 or a.max()>1:
        raise ValueError("Expected RGB in [0,1]")
    return h,w


def blend_region(base, edit, applied, mask, box, strength, feather_px, max_delta):
    """In-place bounded composite; preserve exact pixels outside mask support."""
    x,y,r,b = box
    m = mask[y:b,x:r]
    a = cv2.resize(m,((r-x)*2,(b-y)*2),interpolation=cv2.INTER_NEAREST)
    if feather_px:
        support = np.pad(np.uint8(a>0),1)
        distance = cv2.distanceTransform(support,cv2.DIST_L2,5)[1:-1,1:-1]
        t = np.clip((distance-1)/(2*feather_px),0,1)
        a *= t*t*(3-2*t)
    a *= strength
    weight = torch.from_numpy(a)[None,...,None].to(base.dtype)
    original = base[:,2*y:2*b,2*x:2*r]
    delta = (edit-original).clamp(-max_delta,max_delta)
    original.copy_(torch.where(weight>0,(original+delta*weight).clamp(0,1),original))
    applied[:,2*y:2*b,2*x:2*r] = torch.from_numpy(a)


class KSSuperResolutionPlan:
    CATEGORY = "Porosh/02 Enhance"
    DESCRIPTION = "Prepare native-resolution input for any connected 2x upscaler. Balanced uses an explicit reviewed mask."
    RETURN_TYPES = ("IMAGE", "KS_SR_PLAN", "STRING")
    RETURN_NAMES = ("model_input", "plan", "report")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "mode": (list(MODES),),
            "context_px": ("INT", {"default": 32, "min": 0, "max": 256}),
            "max_region_fraction": ("FLOAT", {"default": .5, "min": .05, "max": 1., "step": .05}),
        }, "optional": {"mask": ("MASK",)}}

    def run(self, image, mode, context_px, max_region_fraction, mask=None):
        h,w = validate_image(image)
        if mode not in MODES or type(context_px) is not int or not 0<=context_px<=256 or not math.isfinite(max_region_fraction) or not .05<=max_region_fraction<=1:
            raise ValueError("Invalid super-resolution planning settings")
        box = (0,0,w,h) if mode=="Quality" else (0,0,0,0)
        m = None
        if mode=="Balanced":
            if mask is None:
                raise ValueError("Balanced requires a reviewed region mask")
            m = mask_frame(mask,0,1,h,w)
            ys = np.flatnonzero((m>0).any(axis=1))
            xs = np.flatnonzero((m>0).any(axis=0))
            if len(ys):
                box = (max(0,int(xs[0])-context_px),max(0,int(ys[0])-context_px),
                       min(w,int(xs[-1])+1+context_px),min(h,int(ys[-1])+1+context_px))
                x,y,r,b = box
                if (r-x)*(b-y)>h*w*max_region_fraction:
                    raise ValueError("Region exceeds configured area cap; reduce mask or choose Quality")
        plan = SRPlan(image,mode,box,m)
        x,y,r,b = box
        crop = image[:,y:b,x:r].contiguous() if plan.needs_model and mode=="Balanced" else image
        fraction = (r-x)*(b-y)/(h*w) if plan.needs_model else 0.
        report = json.dumps({"mode":mode,"model_required":plan.needs_model,
                             "model_input_fraction":fraction,"box":box,
                             "note":"Pixel fraction is not a runtime prediction."})
        return crop,plan,report


class KSImageSuperResolution:
    CATEGORY = "Porosh/02 Enhance"
    DESCRIPTION = "Fast skips the lazy AI branch. Balanced blends only the planned region. Quality uses the full 2x candidate."
    RETURN_TYPES = ("IMAGE","MASK","STRING")
    RETURN_NAMES = ("image","applied_mask","report")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "plan": ("KS_SR_PLAN",),
            "strength": ("FLOAT", {"default": 1., "min": 0., "max": 1.}),
            "feather_px": ("INT", {"default": 8, "min": 0, "max": 64}),
            "max_delta": ("FLOAT", {"default": .15, "min": .01, "max": 1., "step": .01}),
        }, "optional": {"candidate": ("IMAGE", {"lazy": True})}}

    def check_lazy_status(self,plan,strength,feather_px,max_delta,candidate=None):
        return ["candidate"] if plan.needs_model and strength>0 and candidate is None else []

    def run(self,plan,strength,feather_px,max_delta,candidate=None):
        if not isinstance(plan,SRPlan):
            raise ValueError("Expected a super-resolution plan")
        if not (math.isfinite(strength) and 0<=strength<=1 and type(feather_px) is int and 0<=feather_px<=64
                and math.isfinite(max_delta) and .01<=max_delta<=1):
            raise ValueError("Invalid blend settings")
        h,w = validate_image(plan.source)
        applied = torch.zeros((1,h*2,w*2),dtype=torch.float32)
        if not plan.needs_model or strength==0:
            base, = KSDeterministicEnhance().run(plan.source,2,.25,1.,.012,.045)
            return base,applied,json.dumps({"mode":plan.mode,"model_applied":False})
        if candidate is None:
            raise ValueError("Connect a 2x AI candidate to the lazy input")
        x,y,r,b = plan.box
        if not (0<=x<r<=w and 0<=y<b<=h):
            raise ValueError("Invalid planned bounds")
        if validate_image(candidate,MAX_SOURCE_PIXELS*4)!=((b-y)*2,(r-x)*2):
            raise ValueError("Candidate must match the planned crop at exactly 2x")
        if plan.mode=="Quality" and strength==1:
            applied.fill_(1.)
            return candidate,applied,json.dumps({"mode":plan.mode,"model_applied":True,
                "note":"Full backend output; review synthetic details."})
        base, = KSDeterministicEnhance().run(plan.source,2,.25,1.,.012,.045)
        edit = candidate.detach().to(device="cpu",dtype=base.dtype)
        if plan.mode=="Quality":
            out = torch.lerp(base,edit,strength)
            applied.fill_(strength)
        elif plan.mode=="Balanced":
            if plan.mask is None or plan.mask.shape!=(h,w):
                raise ValueError("Invalid region mask")
            blend_region(base,edit,applied,plan.mask,plan.box,strength,feather_px,max_delta)
            out = base
        else:
            raise ValueError("Invalid planned mode")
        return out,applied,json.dumps({"mode":plan.mode,"model_applied":True,
                                     "active_pixels":int((applied>0).sum()),
                                     "note":"Review synthetic details; no semantic identity guarantee."})


NODE_CLASS_MAPPINGS = {"KSSuperResolutionPlan": KSSuperResolutionPlan,
                       "KSImageSuperResolution": KSImageSuperResolution}
NODE_DISPLAY_NAME_MAPPINGS = {"KSSuperResolutionPlan": "KS Super Resolution Plan",
                              "KSImageSuperResolution": "KS Image Super Resolution"}
