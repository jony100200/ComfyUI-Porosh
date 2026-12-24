"""Use ComfyUI's installed raster compositor; no second blend implementation."""
import math
import torch
import numpy as np
from ..AlphaStudio.alpha_core import MAX_PIXELS
from .photo_effects import effects
from .photo_edit import integer,number,apply_recipe,mask_value

MAX_LAYERS=8
MAX_TOTAL_PIXELS=8_388_608
MAX_ADJUSTMENTS=8
ADJUSTMENT_OPS=frozenset({'adjust','curves','color_balance','filter','lut','preset'})

def finish_layer(rgba,settings):
    """Keep source untouched; apply a reversible colour stack and opacity mask."""
    import json
    ops=settings.get('adjustments',[])
    if not isinstance(ops,list) or len(ops)>MAX_ADJUSTMENTS or any(not isinstance(o,dict) or o.get('op') not in ADJUSTMENT_OPS for o in ops):
        raise ValueError('Use up to eight colour/filter adjustments per layer')
    rgb,a=rgba[...,:3],rgba[...,3]
    mask=settings.get('adjustment_mask_array')
    opacity=settings.get('layer_mask_array')
    if opacity is not None:opacity=mask_value(opacity,a.shape)
    if mask is not None:mask=mask_value(mask,a.shape)
    if ops:rgb,a,_=apply_recipe(rgb,a,json.dumps({'version':1,'ops':ops}),mask)
    if opacity is not None:a=a*opacity
    return np.dstack((rgb,a)) if ops or opacity is not None else rgba

def compose(layers,width,height):
    try:
        from comfy_extras import nodes_compositor as native
    except ImportError as exc:
        raise ValueError("This ComfyUI build does not provide the native compositor") from exc
    if not isinstance(layers,list) or not 1<=len(layers)<=MAX_LAYERS:
        raise ValueError("Use one to eight raster layers")
    if type(width) is not int or type(height) is not int or not 0<width*height<=MAX_PIXELS or min(width,height)<1 or max(width,height)>4096:
        raise ValueError("Invalid canvas size")
    total=0;items=[]
    for i,l in enumerate(layers):
        rgba=l["rgba"]
        if rgba.ndim!=3 or rgba.shape[2]!=4 or rgba.dtype!=np.float32 or not np.isfinite(rgba).all() or rgba.min()<0 or rgba.max()>1:
            raise ValueError("Expected finite RGBA layer")
        h,w=rgba.shape[:2]
        total+=h*w
        if total>MAX_TOTAL_PIXELS:raise ValueError("Layer source pixel budget exceeded")
        nw=integer(l,"width",w,1,4096);nh=integer(l,"height",h,1,4096)
        x=integer(l,"x",0,-4096,4096);y=integer(l,"y",0,-4096,4096)
        rotation=math.radians(number(l,"rotation",0,-360,360))
        _,_,bw,bh=native.placed_bounds(x,y,nw,nh,rotation)
        if nw*nh>MAX_PIXELS or bw*bh>MAX_PIXELS:raise ValueError("Transformed layer exceeds pixel budget")
        blend=l.get("blend","normal")
        if blend not in native._LAYER_MODES:raise ValueError("Unknown native blend mode")
        rgba,pad=effects(finish_layer(rgba,l),l)
        if pad:
            px=round(pad*nw/w);py=round(pad*nh/h)
            x-=px;y-=py;nw+=2*px;nh+=2*py
            _,_,bw,bh=native.placed_bounds(x,y,nw,nh,rotation)
            if nw*nh>MAX_PIXELS or bw*bh>MAX_PIXELS:raise ValueError('Transformed effects exceed pixel budget')
        item={"type":"raster","image":torch.from_numpy(np.ascontiguousarray(rgba))[None],
            "name":str(l.get("name","Layer"))[:80],"x":x,"y":y,"w":nw,"h":nh,
            "rotation":rotation,"opacity":number(l,"opacity",1,0,1),"blend_mode":blend,
            "visible":l.get("visible",True) is True,"flip_h":l.get("flip_h",False) is True,
            "flip_v":l.get("flip_v",False) is True,"z_index":i}
        items.append(item)
    frames=native.expand_item_frames(native.document_items({"version":1,"layers":items}))
    tensors=[f["tensor"] for f in frames]
    alphas=[native.frame_alpha(f["tensor"],f["mask"]) for f in frames]
    state=native.state_from_items(frames,(width,height))
    with torch.inference_mode():
        out=native.composite_from_state(tensors,state,alphas)
    return out[0].detach().cpu().numpy()
