"""Model-free, bounded-resolution motion screening; not an anatomy detector."""
import math
import numpy as np
import cv2

def gray_preview(rgb, max_side=320):
    a=np.asarray(rgb)
    if a.ndim!=3 or a.shape[2]!=3 or min(a.shape[:2])<16:
        raise ValueError("Expected RGB image at least 16x16")
    if not np.isfinite(a).all(): raise ValueError("Non-finite frame")
    h,w=a.shape[:2]
    s=min(1.,max_side/max(h,w))
    a=cv2.resize(a.astype(np.float32,copy=False),(max(16,round(w*s)),max(16,round(h*s))),interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(np.rint(np.clip(a,0,1)*255).astype(np.uint8),cv2.COLOR_RGB2GRAY)

def pair_metrics(a,b,fast_fraction=.025):
    """Forward/backward Farneback flow; only textured, in-bounds pixels count."""
    if a.shape!=b.shape: raise ValueError("Frame dimensions changed")
    h,w=a.shape
    flow=lambda x,y: cv2.calcOpticalFlowFarneback(x,y,None,.5,3,15,3,5,1.2,0)
    f=flow(a,b); g=flow(b,a)
    yy,xx=np.mgrid[:h,:w].astype(np.float32)
    mx=xx+f[...,0]; my=yy+f[...,1]
    valid=(mx>=0)&(mx<=w-1)&(my>=0)&(my<=h-1)
    back=cv2.remap(g,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    warped=cv2.remap(b,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    mag=np.linalg.norm(f,axis=-1)
    err=np.linalg.norm(f+back,axis=-1)
    textured=cv2.GaussianBlur(np.abs(cv2.Laplacian(a,cv2.CV_32F)),(9,9),0)>2
    support=valid&textured
    diag=math.hypot(w,h)
    raw=float(np.mean(np.abs(a.astype(np.float32)-b.astype(np.float32)))/255)
    if not support.any():
        return dict(motion_p90=0.,fb_bad=None,warp_error=None,coverage=0.,raw_change=raw,flags=["low_texture"])
    p90=float(np.percentile(mag[support],90)/diag)
    bad=float(np.mean(err[support]>(1.+.15*mag[support])))
    residual=float(np.median(np.abs(a.astype(np.float32)-warped.astype(np.float32))[support])/255)
    coverage=float(support.mean())
    flags=[]
    if p90>=fast_fraction: flags.append("fast_motion")
    if bad>.20: flags.append("flow_inconsistent")
    if residual>.12: flags.append("appearance_change")
    if raw>.35 and residual>.12: flags.append("possible_cut")
    if coverage<.03: flags.append("low_texture")
    return dict(motion_p90=p90,fb_bad=bad,warp_error=residual,coverage=coverage,raw_change=raw,flags=flags)

def inspect(frames,fps=24.,max_side=320,fast_fraction=.025):
    if not math.isfinite(fps) or fps<=0: raise ValueError("Invalid fps")
    prev=None; pairs=[]; n=0
    for n,rgb in enumerate(frames,1):
        cur=gray_preview(rgb,max_side)
        if prev is not None:
            m=pair_metrics(prev,cur,fast_fraction)
            m.update(frame=n-1,time_seconds=round((n-1)/fps,4))
            pairs.append(m)
        prev=cur
    if not n: raise ValueError("Empty video")
    return {"frames":n,"fps":fps,"preview_max_side":max_side,"pairs":pairs,
            "flagged_frames":[m["frame"] for m in pairs if m["flags"]],
            "notice":"Heuristic motion/appearance screening only. Fast motion, occlusion, cuts and intentional effects may flag; no anatomical or identity certification."}
