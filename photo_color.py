"""Float-domain colour controls for photo recipes and editable raster layers."""
from __future__ import annotations
import numpy as np

def curve(rgb,points,channel):
    if channel not in ("rgb","red","green","blue"):
        raise ValueError("Curve channel must be rgb, red, green or blue")
    if not isinstance(points,list) or not 2<=len(points)<=16:
        raise ValueError("Use 2..16 curve points")
    if any(not isinstance(p,list) or len(p)!=2 or any(type(v) not in (int,float) for v in p) for p in points):
        raise ValueError("Curve points must be numeric [input,output] pairs")
    p=np.asarray(points,dtype=np.float64)
    if not np.isfinite(p).all() or p.min()<0 or p.max()>1 or p[0,0]!=0 or p[-1,0]!=1 or not np.all(np.diff(p[:,0])>0):
        raise ValueError("Curve inputs must increase strictly from 0 to 1; outputs in [0,1]")
    if np.array_equal(p[:,0],p[:,1]):return rgb
    result=rgb.copy()
    # Explicit channel selection; exact interpolation, bounded strips.
    channels=range(3) if channel=="rgb" else [("red","green","blue").index(channel)]
    rows=max(1,262144//rgb.shape[1])
    for y in range(0,rgb.shape[0],rows):
        for c in channels:
            result[y:y+rows,:,c]=np.interp(rgb[y:y+rows,:,c],p[:,0],p[:,1])
    return result

def balance(rgb,shadows,midtones,highlights,preserve_luma=True):
    vals=[]
    for v in (shadows,midtones,highlights):
        if not isinstance(v,list) or len(v)!=3 or any(type(x) not in (int,float) for x in v):
            raise ValueError("Colour balance requires three RGB shifts per tonal range")
        a=np.asarray(v,np.float32)
        if not np.isfinite(a).all() or np.abs(a).max()>.25:raise ValueError("Balance shifts must be -0.25..0.25")
        vals.append(a)
    if not any(np.any(v) for v in vals):return rgb
    result=rgb.copy();weights=np.array([.2126,.7152,.0722],np.float32)
    rows=max(1,262144//rgb.shape[1])
    for y in range(0,rgb.shape[0],rows):
        src=rgb[y:y+rows]
        l=(src*weights).sum(axis=-1)
        # Piecewise triangular weights partition unity.
        shadow=np.maximum(1-2*l,0);high=np.maximum(2*l-1,0);mid=1-shadow-high
        d=shadow[...,None]*vals[0]+mid[...,None]*vals[1]+high[...,None]*vals[2]
        if preserve_luma:d-=(d*weights).sum(axis=-1,keepdims=True)
        result[y:y+rows]=np.clip(src+d,0,1)
    return result
