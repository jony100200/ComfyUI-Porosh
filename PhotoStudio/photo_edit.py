"""Bounded CPU editing recipe, shared by graph and workspace.

Straight RGB/opacity; selection white=edit, foreground white=keep.
No inference, no filesystem or network access.
"""
from __future__ import annotations

import json
import math
import cv2
import numpy as np
import torch

from ..AlphaStudio.alpha_core import MAX_PIXELS, validate, refine_edges
from .photo_nodes import PoroshPhotoAdjust
from ..PortraitFinish import portrait_core
from . import photo_color
from . import photo_lut
from . import photo_filters
from . import photo_presets
from .photo_io import PHOTO_MAX_PIXELS
from ..core.native_core import recipe_blend

MAX_OPS = 24
LARGE_OPS = {"adjust","select_all","select_invert","select_rect","crop","flip_horizontal","flip_vertical","rotate90","cutout","resize","curves","color_balance","fill","lut"}

def validate_photo(rgb,alpha):
    if rgb.ndim!=3 or rgb.shape[-1]!=3 or alpha.shape!=rgb.shape[:2] or not 0<alpha.size<=PHOTO_MAX_PIXELS or max(alpha.shape)>8192:
        raise ValueError("Expected aligned RGB/opacity within 8 Mi pixels")
    for v in (rgb,alpha):
        if v.dtype!=np.float32 or not np.isfinite(v).all() or v.min()<0 or v.max()>1:
            raise ValueError("Expected finite float32 values in [0,1]")

def rgb_photo(image):
    if image.ndim!=4 or image.shape[0]!=1 or image.shape[-1]!=3 or not image.is_floating_point():
        raise ValueError("Connect one RGB photo")
    if not 0<image.shape[1]*image.shape[2]<=PHOTO_MAX_PIXELS:
        raise ValueError("Photo exceeds 8 Mi pixels")
    v=image[0].detach().to(device="cpu",dtype=torch.float32).numpy()
    validate_photo(v,np.zeros(v.shape[:2],np.float32))
    return v

def number(op, key, default, lo, hi):
    v = op.get(key, default)
    if type(v) not in (int, float) or not math.isfinite(v) or not lo <= v <= hi:
        raise ValueError(f"Invalid {key}: expected {lo}..{hi}")
    return float(v)

def integer(op, key, default, lo, hi):
    v = number(op, key, default, lo, hi)
    if int(v) != v:
        raise ValueError(f"{key} must be an integer")
    return int(v)

def mask_value(m, shape):
    if m is None:
        return np.ones(shape, np.float32)
    if m.shape != shape or m.dtype != np.float32 or not np.isfinite(m).all() or m.min() < 0 or m.max() > 1:
        raise ValueError("Expected aligned finite float32 mask in [0,1]")
    return m.copy()

def mix(src, result, mask):
    out = np.subtract(result,src)
    np.multiply(out,mask[...,None],out=out)
    np.add(out,src,out=out)
    np.copyto(out,src,where=mask[...,None]==0)
    return np.clip(out,0,1,out=out)

def blur(a, r):
    return cv2.GaussianBlur(a, (0, 0), r) if r else a

def resize_rgba(rgb, alpha, w, h):
    # Resample premultiplied colour to avoid fringes, then restore straight RGB.
    a = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
    premul = cv2.resize(rgb * alpha[..., None], (w, h), interpolation=cv2.INTER_LINEAR)
    hidden = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    out = np.divide(premul, np.maximum(a[..., None], 1e-7))
    return np.where(a[..., None] > 1e-7, out, hidden).clip(0, 1), a.clip(0, 1)

def parse_recipe(value):
    if not isinstance(value, str) or len(value) > 4_000_000:
        raise ValueError("Recipe must be JSON text under 4 MB")
    data = json.loads(value)
    if not isinstance(data, dict) or data.get("version") != 1 or set(data) != {"version", "ops"}:
        raise ValueError("Expected version-1 recipe with ops")
    ops = data["ops"]
    if not isinstance(ops, list) or len(ops) > MAX_OPS or any(not isinstance(o, dict) for o in ops):
        raise ValueError("Expected at most 24 edit operations")
    if len(value)>32768 and not any(o.get('op')=='lut' for o in ops):
        raise ValueError('Non-LUT recipe exceeds 32 KiB')
    photo_presets.expand(ops,MAX_OPS)  # validate cumulative operation budget
    return ops

def _apply_alpha(rgb, alpha, selected, op, kind, blend):
    if kind == "cutout":
        # Selection is an explicitly supplied/painted foreground mask.
        alpha = alpha * selected
    elif kind == "chroma":
        channel = {"green":1,"blue":2}.get(op.get("key","green"))
        if channel is None: raise ValueError("Key must be green or blue")
        tol = number(op,"tolerance",.15,0,1)
        soft = number(op,"softness",.15,.001,1)
        spill = number(op,"despill",0,0,1)
        dominance = rgb[...,channel] - np.maximum(rgb[...,(channel+1)%3],rgb[...,(channel+2)%3])
        remove = ((dominance-tol)/soft).clip(0,1)*selected
        alpha *= 1-remove
        if spill:
            rgb[...,channel] -= np.maximum(dominance,0)*remove*spill
    elif kind == "alpha_polish":
        # Recovered legacy operations are explicit, neutral by default.
        choke = integer(op,"choke",0,-16,16)
        feather = number(op,"feather",0,0,16)
        strength = number(op,"strength",0,0,1)
        matte = op.get("matte","none")
        if matte not in ("none","white","black"):
            if not isinstance(matte,str) or len(matte)!=7 or not matte.startswith("#"):
                raise ValueError("Expected none, white, black or #RRGGBB")
            try: bg=np.array([int(matte[i:i+2],16) for i in (1,3,5)],np.float32)/255
            except ValueError: raise ValueError("Invalid matte colour")
        else:bg=np.float32(1 if matte=="white" else 0)
        if strength:
            if matte=="none":
                fixed,_ = refine_edges(rgb,alpha,radius=3,strength=strength)
                rgb = blend(rgb,fixed,selected)
            else:
                edge = (alpha > .05) & (alpha < .99)
                a = alpha[...,None]
                fg = ((rgb-(1-a)*bg)/np.maximum(a,.05)).clip(0,1)
                rgb = blend(rgb,fg,selected*edge*strength)
        spill=number(op,"despill",0,0,1)
        key=op.get("spill_key","green")
        channel={"green":1,"blue":2}.get(key)
        if channel is None:raise ValueError("Invalid spill key")
        if spill:
            edge=(alpha>.01)&(alpha<.99)
            dominance=np.maximum(rgb[...,channel]-np.maximum(rgb[...,(channel+1)%3],rgb[...,(channel+2)%3]),0)
            rgb[...,channel]-=dominance*edge*selected*spill
        if choke or feather:
            a = alpha
            if choke:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*abs(choke)+1,)*2)
                a = (cv2.erode if choke>0 else cv2.dilate)(a,kernel)
            a = blur(a,feather).clip(0,1)
            alpha = alpha+(a-alpha)*selected
        padding=integer(op,"padding",0,0,8)
        if padding:
            core=(alpha>=.99).astype(np.float32)
            hidden=(alpha==0)&(selected>0)
            working=rgb.copy()
            for _ in range(padding):
                weight=cv2.boxFilter(core,-1,(3,3),normalize=False)
                update=hidden&(core==0)&(weight>0)
                if not update.any():break
                for c in range(3):
                    sums=cv2.boxFilter(working[...,c]*core,-1,(3,3),normalize=False)
                    working[...,c][update]=sums[update]/weight[update]
                core[update]=1
            rgb=blend(rgb,working,selected*hidden)
    return rgb, alpha

def _apply_geometry(rgb, alpha, selected, op, kind, h, w):
    if kind == "crop":
        x = integer(op,"x",0,0,w-1); y = integer(op,"y",0,0,h-1)
        rw = integer(op,"width",w-x,1,w-x); rh = integer(op,"height",h-y,1,h-y)
        rgb,alpha,selected = [v[y:y+rh,x:x+rw].copy() for v in (rgb,alpha,selected)]
    elif kind == "resize":
        nw = integer(op,"width",w,1,8192); nh = integer(op,"height",h,1,8192)
        if nw*nh > PHOTO_MAX_PIXELS: raise ValueError("Resize exceeds pixel limit")
        if (nw,nh)!=(w,h):
            rgb,alpha = resize_rgba(rgb,alpha,nw,nh)
            selected = cv2.resize(selected,(nw,nh),interpolation=cv2.INTER_LINEAR)
    elif kind in ("flip_horizontal","flip_vertical","rotate90"):
        if kind=="rotate90":
            transform = lambda v: np.rot90(v,-1).copy()
        else:
            axis = 1 if kind=="flip_horizontal" else 0
            transform = lambda v: np.flip(v,axis).copy()
        rgb,alpha,selected = map(transform,(rgb,alpha,selected))
    return rgb, alpha, selected

def apply_recipe(rgb, alpha, recipe, selection=None, donor=None, reference=None, reports=None, *, blend=None):
    blend = recipe_blend(mix) if blend is None else blend
    validate_photo(rgb, alpha)
    ops = parse_recipe(recipe)
    if any(o.get("op") in ("portrait_detail","tone_match") for o in ops) and any(o.get("op") in ("crop","resize","rotate90","flip_horizontal","flip_vertical") for o in ops):
        raise ValueError("Apply geometry edits separately and supply aligned references")
    rgb, alpha = rgb.copy(), alpha.copy()
    selected = mask_value(selection, alpha.shape)
    for op in ops:
        kind = op.get("op")
        h, w = alpha.shape
        if alpha.size>MAX_PIXELS and kind not in LARGE_OPS:
            raise ValueError("This operation is limited to 4 Mi pixels; crop the working region first")
        if kind == "select_all":
            selected.fill(1)
        elif kind == "select_invert":
            selected = 1 - selected
        elif kind == "select_wand":
            x=integer(op,"x",0,0,w-1); y=integer(op,"y",0,0,h-1)
            tol=number(op,"tolerance",.12,0,1)
            eligible=(np.max(np.abs(rgb-rgb[y,x]),axis=-1)<=tol).astype(np.uint8)
            cv2.floodFill(eligible,None,(x,y),2,flags=4)
            found=(eligible==2).astype(np.float32)
            mode=op.get("mode","replace")
            if mode=="replace":selected=found
            elif mode=="add":selected=np.maximum(selected,found)
            elif mode=="subtract":selected*=1-found
            else:raise ValueError("Unknown selection mode")
        elif kind == "select_rect":
            x = integer(op, "x", 0, 0, w-1); y = integer(op, "y", 0, 0, h-1)
            rw = integer(op, "width", w-x, 1, w-x); rh = integer(op, "height", h-y, 1, h-y)
            found = np.zeros((h,w), np.float32)
            found[y:y+rh, x:x+rw] = 1
            mode=op.get("mode","replace")
            if mode=="replace":selected=found
            elif mode=="add":selected=np.maximum(selected,found)
            elif mode=="subtract":selected*=1-found
            else:raise ValueError("Unknown selection mode")
        elif kind == "select_feather":
            selected = blur(selected, number(op, "radius", 0, 0, 32)).clip(0,1)
        elif kind == "select_grow":
            n = integer(op, "pixels", 0, -32, 32)
            if n:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*abs(n)+1,)*2)
                selected = (cv2.dilate if n>0 else cv2.erode)(selected,kernel)
        elif kind == "adjust":
            vals = [number(op,k,1,lo,3) for k,lo in (("brightness",0),("contrast",0),("saturation",0),("gamma",.1))]
            strength = number(op,"strength",1,0,1)
            result, = PoroshPhotoAdjust().run(torch.from_numpy(rgb)[None],*vals,strength,torch.from_numpy(selected)[None])
            rgb = result[0].numpy()
            # Optional controls, same mask and float-domain implementation.
            ev = number(op,"exposure",0,-4,4)
            hue = number(op,"hue",0,-180,180)
            black = number(op,"black",0,0,.99); white = number(op,"white",1,.01,1)
            if black >= white:
                raise ValueError("Black level must be below white")
            if strength and (ev or hue or black or white != 1):
                out = ((rgb * 2**ev - black)/(white-black)).clip(0,1)
                if hue:
                    hsv = cv2.cvtColor(out,cv2.COLOR_RGB2HSV)
                    hsv[...,0] = (hsv[...,0]+hue)%360
                    out = cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB)
                rgb = blend(rgb,out,selected*strength)
        elif kind == "curves":
            strength=number(op,"strength",1,0,1)
            adjusted=photo_color.curve(rgb,op.get("points",[[0,0],[1,1]]),op.get("channel","rgb"))
            if strength and adjusted is not rgb:rgb=blend(rgb,adjusted,selected*strength)
        elif kind == "color_balance":
            strength=number(op,"strength",1,0,1)
            adjusted=photo_color.balance(rgb,op.get("shadows",[0,0,0]),op.get("midtones",[0,0,0]),op.get("highlights",[0,0,0]),op.get("preserve_luma",True) is True)
            if strength and adjusted is not rgb:rgb=blend(rgb,adjusted,selected*strength)
        elif kind == "lut":
            strength=number(op,"strength",1,0,1)
            adjusted=photo_lut.grade(rgb,op.get("cube",""))
            if strength:rgb=blend(rgb,adjusted,selected*strength)
        elif kind == "fill":
            color=op.get("color","#000000")
            if not isinstance(color,str) or len(color)!=7 or color[0]!="#":raise ValueError("Expected #RRGGBB fill colour")
            try:color=np.array([int(color[i:i+2],16) for i in (1,3,5)],np.float32)/255
            except ValueError:raise ValueError("Invalid fill colour")
            strength=number(op,"strength",1,0,1)
            if strength:rgb=blend(rgb,np.broadcast_to(color,rgb.shape),selected*strength)
        elif kind == "preset":
            strength=number(op,"strength",1,0,1)
            if strength:
                stack=json.dumps({"version":1,"ops":photo_presets.PRESETS[op["name"]]})
                adjusted,_,_=apply_recipe(rgb,alpha,stack,blend=blend)
                rgb=blend(rgb,adjusted,selected*strength)
        elif kind == "filter":
            preset = op.get("preset")
            amount = number(op,"amount",0,0,1)
            radius = number(op,"radius",1,0.1,16)
            if preset not in photo_filters.FILTERS:raise ValueError("Unknown filter preset")
            levels=integer(op,"levels",8,2,256)
            sigma=number(op,"sigma_color",.12,.001,1)
            threshold=number(op,"threshold",.7,0,.99)
            shift=number(op,"shift",0,-.25,.25)
            if amount:
                out=photo_filters.apply(rgb,preset,radius,levels,sigma,threshold,shift,
                    matrix=op.get("matrix"),black=number(op,"black",0,0,.99),
                    white=number(op,"white",1,.01,1),gamma=number(op,"gamma",1,.1,3),
                    out_min=number(op,"out_min",0,0,1),out_max=number(op,"out_max",1,0,1),
                    iterations=integer(op,"iterations",4,1,8))
                rgb=blend(rgb,out,selected*amount)
        elif kind in ("cutout", "chroma", "alpha_polish"):
            rgb, alpha = _apply_alpha(rgb, alpha, selected, op, kind, blend)
        elif kind in ("crop", "resize", "flip_horizontal", "flip_vertical", "rotate90"):
            rgb, alpha, selected = _apply_geometry(rgb, alpha, selected, op, kind, h, w)
        elif kind == "portrait_retouch":
            rgb,report=portrait_core.retouch(rgb,selected,op.get("mode","soften_tone"),
                number(op,"strength",0,0,1),number(op,"radius",3,.5,16),integer(op,"seed",0,0,2**32-1))
            if reports is not None:reports.append(report)
        elif kind == "portrait_detail":
            if donor is None:raise ValueError("Connect an explicitly aligned donor")
            rgb,report=portrait_core.detail(rgb,selected,donor,op.get("profile","photoreal"),
                number(op,"strength",.75,0,1),number(op,"limit",.06,.001,.15),op.get("channels","luminance"))
            if reports is not None:reports.append(report)
        elif kind == "tone_match":
            if reference is None:raise ValueError("Connect a separate reference mask")
            rgb,report=portrait_core.tone(rgb,selected,reference,number(op,"strength",.6,0,1),
                number(op,"luma",.35,0,1),number(op,"radius",8,.5,32),op.get("contrast",False) is True)
            if reports is not None:reports.append(report)
        elif kind == "clone":
            dx=integer(op,"dx",0,-w+1,w-1);dy=integer(op,"dy",0,-h+1,h-1)
            if dx or dy:
                if np.mean(selected>.01)>.15:raise ValueError("Select a small clone region")
                fixed=rgb.copy()
                x0=max(0,-dx);x1=min(w,w-dx);y0=max(0,-dy);y1=min(h,h-dy)
                valid=np.zeros_like(selected);valid[y0:y1,x0:x1]=1
                if np.any((selected>0)&(valid==0)):raise ValueError("Clone source is outside image")
                fixed[y0:y1,x0:x1]=rgb[y0+dy:y1+dy,x0+dx:x1+dx]
                rgb=blend(rgb,fixed,selected)
        elif kind == "repair":
            # Explicit selected small defect; no automatic skin detection.
            if selected.max()>0:
                if float(np.mean(selected>.01))>.15:
                    raise ValueError("Select a small defect (at most 15% of the image)")
                radius = number(op,"radius",3,1,16)
                hard = (selected>.01).astype(np.uint8)
                # OpenCV supports single-channel float inpaint; avoid uint8 loss.
                fixed = np.stack([cv2.inpaint(rgb[...,c],hard,radius,cv2.INPAINT_TELEA) for c in range(3)],axis=-1).clip(0,1)
                rgb = blend(rgb,fixed,selected)
        else:
            raise ValueError(f"Unknown operation {kind!r}")
        validate_photo(rgb,alpha)
    return np.ascontiguousarray(rgb), np.ascontiguousarray(alpha), np.ascontiguousarray(selected)
