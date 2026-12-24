"""Separated regional super-resolution using ordinary Comfy image lists."""
from dataclasses import dataclass
import json
import math

import cv2
import numpy as np
import torch

from .super_resolution import validate_image, blend_region, MAX_SOURCE_PIXELS
from ..KSMotionCheck.regional import KSDeterministicEnhance, mask_frame


@dataclass(frozen=True)
class RegionSRPlan:
    image: torch.Tensor
    mask: np.ndarray
    boxes: tuple[tuple[int,int,int,int], ...]


def region_boxes(mask, context, max_regions, max_fraction):
    """Merge intersecting context rectangles; fail rather than exceed the budget."""
    h,w = mask.shape
    if (type(context) is not int or not 0<=context<=256
            or type(max_regions) is not int or not 1<=max_regions<=8
            or not math.isfinite(max_fraction) or not .05<=max_fraction<=1):
        raise ValueError("Invalid region limits")
    # Reject pathological masks before allocating per-component statistics.
    support = np.uint8(mask>0)
    count, labels = cv2.connectedComponents(support,connectivity=8)
    del labels
    if count>65:
        raise ValueError("Mask has more than 64 components; simplify it")
    if count<=1:
        return ()
    if count==2:
        rectangles = [cv2.boundingRect(support)]
    else:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(support,connectivity=8)
        del labels
        rectangles = stats[1:,:4]
    boxes=[]
    for x,y,bw,bh in rectangles:
        x,y,bw,bh = map(int,(x,y,bw,bh))
        box=(max(0,x-context),max(0,y-context),
             min(w,x+bw+context),min(h,y+bh+context))
        i=0
        while i<len(boxes):
            a=boxes[i]
            if box[0]<a[2] and a[0]<box[2] and box[1]<a[3] and a[1]<box[3]:
                box=(min(box[0],a[0]),min(box[1],a[1]),max(box[2],a[2]),max(box[3],a[3]))
                boxes.pop(i)
                i=0
            else:
                i+=1
        boxes.append(box)
    if len(boxes)>max_regions or sum((r-x)*(b-y) for x,y,r,b in boxes)>h*w*max_fraction:
        raise ValueError("Region count or area exceeds budget; simplify mask or choose Quality")
    return tuple(sorted(boxes,key=lambda a:(a[1],a[0])))


class KSMultiRegionSRPlan:
    CATEGORY="Porosh/02 Enhance"
    DESCRIPTION="Prepare separate native-resolution crops for a compatible 2x upscaler using a reviewed mask."
    RETURN_TYPES=("IMAGE","KS_MULTI_SR_PLAN","STRING")
    RETURN_NAMES=("model_inputs","plan","report")
    OUTPUT_IS_LIST=(True,False,False)
    FUNCTION="run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "image":("IMAGE",),"mask":("MASK",),
            "context_px":("INT",{"default":32,"min":0,"max":256}),
            "max_regions":("INT",{"default":4,"min":1,"max":8}),
            "max_region_fraction":("FLOAT",{"default":.5,"min":.05,"max":1.,"step":.05})}}

    def run(self,image,mask,context_px,max_regions,max_region_fraction):
        h,w=validate_image(image)
        m=mask_frame(mask,0,1,h,w)
        boxes=region_boxes(m,context_px,max_regions,max_region_fraction)
        crops=[image[:,y:b,x:r].contiguous() for x,y,r,b in boxes]
        fraction=sum((r-x)*(b-y) for x,y,r,b in boxes)/(h*w)
        # Supply a valid placeholder when empty; the downstream lazy gate skips it.
        return crops or [image],RegionSRPlan(image,m,boxes),json.dumps({
            "regions":len(boxes),"boxes":boxes,"model_input_fraction":fraction,
            "note":"Area is not a runtime estimate; model padding also affects cost."})


class KSMultiRegionSRMerge:
    CATEGORY="Porosh/02 Enhance"
    DESCRIPTION="Merge independent 2x restoration results into a shared conventional upscale."
    RETURN_TYPES=("IMAGE","MASK","STRING")
    RETURN_NAMES=("image","applied_mask","report")
    INPUT_IS_LIST=True
    FUNCTION="run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "plan":("KS_MULTI_SR_PLAN",),
            "strength":("FLOAT",{"default":1.,"min":0.,"max":1.}),
            "feather_px":("INT",{"default":8,"min":0,"max":64}),
            "max_delta":("FLOAT",{"default":.15,"min":.01,"max":1.,"step":.01})},
            "optional":{"candidates":("IMAGE",{"lazy":True})}}

    def check_lazy_status(self,plan,strength,feather_px,max_delta,candidates=None):
        return ["candidates"] if plan[0].boxes and strength[0]>0 and (
            candidates is None or any(x is None for x in candidates)) else []

    def run(self,plan,strength,feather_px,max_delta,candidates=None):
        if any(len(v)!=1 for v in (plan,strength,feather_px,max_delta)):
            raise ValueError("Expected one source plan and one set of blend settings")
        p,s,f,d=plan[0],strength[0],feather_px[0],max_delta[0]
        if (not isinstance(p,RegionSRPlan) or not math.isfinite(s) or not 0<=s<=1
                or type(f) is not int or not 0<=f<=64 or not math.isfinite(d) or not .01<=d<=1):
            raise ValueError("Invalid region plan or blend settings")
        h,w=validate_image(p.image)
        applied=torch.zeros((1,h*2,w*2),dtype=torch.float32)
        if p.boxes and s>0:
            if candidates is None or len(candidates)!=len(p.boxes):
                raise ValueError("Exactly one 2x candidate per planned region is required")
            for candidate,(x,y,r,b) in zip(candidates,p.boxes):
                if candidate is None or validate_image(candidate,MAX_SOURCE_PIXELS*4)!=((b-y)*2,(r-x)*2):
                    raise ValueError("Candidate must match region dimensions at 2x")
        base,=KSDeterministicEnhance().run(p.image,2,.25,1.,.012,.045)
        if p.boxes and s>0:
            for candidate,box in zip(candidates,p.boxes):
                blend_region(base,candidate.detach().to(device="cpu",dtype=base.dtype),applied,p.mask,box,s,f,d)
        return base,applied,json.dumps({"regions":len(p.boxes) if s>0 else 0,
            "active_pixels":int((applied>0).sum()),
            "note":"Inspect restored details; geometry checks do not guarantee identity."})


NODE_CLASS_MAPPINGS={"KSMultiRegionSRPlan":KSMultiRegionSRPlan,"KSMultiRegionSRMerge":KSMultiRegionSRMerge}
NODE_DISPLAY_NAME_MAPPINGS={"KSMultiRegionSRPlan":"KS Multi-Region SR Plan","KSMultiRegionSRMerge":"KS Multi-Region SR Merge"}
