"""Portrait finishing: explicit masks, real detail first, no hidden models."""
from __future__ import annotations
import math
import cv2
import numpy as np
from ..AlphaStudio.alpha_core import validate
from ..KSMotionCheck.donor_detail import restore_detail, donor_luminance

PROFILES = {
    "photoreal": ((2.5,1.),(8.,.35)),
    "photoreal_soft": ((2.5,.65),),
    "painterly": ((3.,.35),(10.,.85)),
    "faceted": ((18.,.9),),
    "faceted_painterly": ((6.,.4),(14.,.85)),
    "anime_cel": ((20.,.95),),
}
def bound(value, lo, hi, name):
    if not math.isfinite(value) or not lo<=value<=hi:
        raise ValueError(f"{name} must be {lo}..{hi}")
    return float(value)

def check(rgb, mask):
    validate(rgb,mask)

def blend(rgb, delta, mask):
    out=np.clip(rgb+delta*mask[...,None],0,1)
    np.copyto(out,rgb,where=mask[...,None]==0)
    return out

def gray(rgb):return cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
def blur(x,r):return cv2.GaussianBlur(x,(0,0),r) if r else x

def measure(before,after,mask,radius=3.):
    active=mask>0
    a,b=gray(before),gray(after)
    if not active.any():return {"edited_pixels":0,"detail_before":0.,"detail_after":0.,"low_band_mae":0.,"local_overshoot_fraction":0.}
    kernel=np.ones((3,3),np.uint8)
    over=(b>cv2.dilate(a,kernel)+2/255)|(b<cv2.erode(a,kernel)-2/255)
    return {"edited_pixels":int(np.count_nonzero(active)),
            "detail_before":float(np.std((a-blur(a,radius))[active])),
            "detail_after":float(np.std((b-blur(b,radius))[active])),
            "low_band_mae":float(np.mean(np.abs(blur(a,max(12.,radius*4))-blur(b,max(12.,radius*4)))[active])),
            "local_overshoot_fraction":float(np.mean(over[active])),
            "note":"Comparative measures, not proof of identity or halo-free result."}

def detail(rgb,mask,donor,profile="photoreal",strength=.75,limit=.06,channels="luminance"):
    check(rgb,mask)
    strength=bound(strength,0,1,"strength");limit=bound(limit,.001,.15,"limit")
    if channels not in ("luminance","rgb"):raise ValueError("Unknown detail channel mode")
    if profile not in PROFILES and profile!="auto":raise ValueError("Unknown detail profile")
    if donor is None or not strength or not mask.any():
        return rgb,{"mode":"unchanged","reason":"No aligned donor or no active edit"}
    check(donor,mask)
    if donor.shape!=rgb.shape:raise ValueError("Donor must be explicitly aligned to source")
    if profile=="auto":
        d=gray(donor)
        radii=(1.5,2.5,4.,6.,8.,12.)
        energies=[float(np.std((d-blur(d,r))[mask>.5])) if (mask>.5).any() else 0. for r in radii]
        r=next((r for r,e in zip(radii,energies) if e>=.7*energies[-1]),radii[0])
        bands=((r,1.),)
    else:bands=PROFILES[profile]
    if len(bands)==1 and channels=="luminance":
        r,s=bands[0];out=restore_detail(rgb,donor,mask,strength*s,r,0.,limit)
    else:
        # Reuse the existing donor guard; no second competing alignment heuristic.
        a,d=donor_luminance(rgb,donor,mask,max(r for r,_ in bands))
        diff=donor-rgb if channels=="rgb" else d-a
        prior=diff;delta=np.zeros_like(diff)
        for radius,weight in bands:
            low=blur(diff,radius)
            delta+=(prior-low)*weight*strength
            prior=low
        delta=np.clip(delta,-limit,limit)
        out=blend(rgb,delta if channels=="rgb" else delta[...,None],mask)
    return out,{"mode":"donor detail","profile":profile,"channels":channels,**measure(rgb,out,mask)}

def tone(rgb,target,reference,strength=.6,luma=.35,radius=8.,contrast=False):
    check(rgb,target);check(rgb,reference)
    strength=bound(strength,0,1,"strength");luma=bound(luma,0,1,"luma")
    radius=bound(radius,.5,32,"radius")
    t=target>.5;r=(reference>.5)&(target<=.01)
    nt,nr=int(t.sum()),int(r.sum())
    report={"mode":"reference tone","target_pixels":nt,"reference_pixels":nr}
    if min(nt,nr)<200 or strength==0:
        return rgb,{**report,"status":"unchanged","reason":"Need at least 200 distinct target/reference pixels and nonzero strength"}
    low=blur(rgb,radius)
    # Match only the low band in YCrCb, using median/MAD and bounded gain.
    ycc=cv2.cvtColor(low,cv2.COLOR_RGB2YCrCb)
    tm=np.median(ycc[t],axis=0);rm=np.median(ycc[r],axis=0)
    shift=np.clip(rm-tm,-.2,.2)*strength;shift[0]*=luma
    gain=1.
    if contrast:
        ts=float(np.median(np.abs(ycc[...,0][t]-tm[0])))
        rs=float(np.median(np.abs(ycc[...,0][r]-rm[0])))
        if ts>1e-4:gain=1+(float(np.clip(rs/ts,.625,1.6))-1)*strength*luma
    updated=ycc+shift
    updated[...,0]+=(ycc[...,0]-tm[0])*(gain-1)
    # Subtract the same inverse-transform baseline to avoid conversion drift.
    delta=cv2.cvtColor(updated,cv2.COLOR_YCrCb2RGB)-cv2.cvtColor(ycc,cv2.COLOR_YCrCb2RGB)
    out=blend(rgb,delta,target)
    return out,{**report,"status":"applied","shift_y_cr_cb":shift.tolist(),"gain":gain,**measure(rgb,out,target)}

def retouch(rgb,mask,mode,strength=.3,radius=3.,seed=0):
    check(rgb,mask);strength=bound(strength,0,1,"strength");radius=bound(radius,.5,16,"radius")
    if mode not in ("soften_tone","dodge","burn","local_contrast","microtexture"):
        raise ValueError("Unknown retouch mode")
    if not strength or not mask.any():return rgb,{"mode":mode,"status":"unchanged"}
    if mode=="soften_tone":
        low=blur(rgb,radius)
        delta=(blur(low,radius*3)-low)*strength*.6
    elif mode in ("dodge","burn"):
        delta=(1 if mode=="dodge" else -1)*strength*.12
        delta=delta*(4*rgb*(1-rgb))
    elif mode=="local_contrast":
        delta=(blur(rgb,radius)-blur(rgb,radius*3))*strength*.6
    else:
        # Explicit seeded invention, never described as restored pores.
        if type(seed) is not int or not 0<=seed<=2**32-1:raise ValueError("Invalid seed")
        n=np.random.default_rng(seed).standard_normal(mask.shape).astype(np.float32)
        n=blur(n,radius)-blur(n,radius*3)
        n/=max(float(n.std()),1e-6)
        lum=gray(rgb)
        delta=(np.clip(n,-3,3)*4*lum*(1-lum)*strength*.012)[...,None]
    out=blend(rgb,np.clip(delta,-.12,.12),mask)
    return out,{"mode":mode,"synthetic":mode=="microtexture",**measure(rgb,out,mask)}
