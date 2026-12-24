"""Shared float-domain filters for graph recipes, layer stacks and folder batches.
No hidden model, filesystem access or 8-bit intermediates.
"""
import cv2
import numpy as np

FILTERS=("grayscale","blur","sharpen","invert","posterize","bilateral","high_pass_soft","vignette","bloom","vibrance","temperature","tint","kuwahara","anisotropic_smooth","edge_boost","channel_mixer","auto_levels","levels")
def kuwahara(rgb,radius):
    """Quadrant means, streaming best variance; no 4x full-image stack."""
    n=int(radius)+1
    h,w=rgb.shape[:2];out=np.empty_like(rgb);best=np.full((h,w),np.inf,np.float32)
    # Anchor the kernel in each quadrant; reflect101 matches ordinary image reflection.
    for anchor in ((0,0),(n-1,0),(0,n-1),(n-1,n-1)):
        mean=cv2.boxFilter(rgb,-1,(n,n),anchor=anchor,borderType=cv2.BORDER_REFLECT_101)
        sq=cv2.sqrBoxFilter(rgb,cv2.CV_32F,(n,n),anchor=anchor,borderType=cv2.BORDER_REFLECT_101)
        sq-=mean*mean
        score=sq.mean(axis=-1)
        mask=score<best
        np.copyto(out,mean,where=mask[...,None]);np.copyto(best,score,where=mask)
    return np.clip(out,0,1,out=out)

def anisotropic(rgb,iterations,kappa):
    """Four-neighbour edge-aware diffusion, explicit bounded iterations."""
    out=rgb.copy()
    for _ in range(iterations):
        delta=np.zeros_like(out)
        for a,b,da,db in ((out[1:],out[:-1],delta[1:],delta[:-1]),(out[:,1:],out[:,:-1],delta[:,1:],delta[:,:-1])):
            diff=b-a
            conduct=1/(1+np.mean(diff*diff,axis=-1,keepdims=True)/(kappa*kappa))
            diff*=conduct
            da+=diff;db-=diff
        out+=delta*.2
    return np.clip(out,0,1,out=out)

def apply(rgb,preset,radius=1.,levels=8,sigma_color=.12,threshold=.7,shift=0.,*,matrix=None,black=0.,white=1.,gamma=1.,out_min=0.,out_max=1.,iterations=4):
    if preset not in FILTERS:raise ValueError("Unknown filter preset")
    if preset=="kuwahara":return kuwahara(rgb,min(8,max(1,round(radius))))
    if preset=="anisotropic_smooth":return anisotropic(rgb,iterations,sigma_color)
    if preset=="channel_mixer":
        m=np.asarray(matrix if matrix is not None else [[1,0,0],[0,1,0],[0,0,1]],np.float32)
        if m.shape!=(3,3) or not np.isfinite(m).all() or np.abs(m).max()>2:raise ValueError("Channel matrix must be 3x3 in [-2,2]")
        if np.array_equal(m,np.eye(3,dtype=np.float32)):return rgb
        return np.clip(cv2.transform(rgb,m),0,1)
    if preset in ("levels","auto_levels"):
        if preset=="auto_levels":
            lo,hi=np.percentile(rgb,[1,99])
            if hi-lo<1e-6:return rgb
            black,white=float(lo),float(hi)
        if black>=white or out_min>out_max:raise ValueError("Invalid levels range")
        v=np.clip((rgb-black)/(white-black),0,1)
        if gamma!=1:v**=1/gamma
        return v*(out_max-out_min)+out_min
    if preset=="edge_boost":
        lum=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        low=cv2.GaussianBlur(lum,(0,0),radius)
        return np.clip(rgb+(lum-low)[...,None],0,1)
    if preset=="grayscale":return np.repeat(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)[...,None],3,axis=-1)
    if preset=="invert":return 1-rgb
    if preset=="posterize":return np.rint(rgb*(levels-1))/(levels-1)
    if preset=="bilateral":return cv2.bilateralFilter(rgb,2*int(np.ceil(radius))+1,sigma_color,radius)
    if preset in ("temperature","tint"):
        offsets=np.array([shift,0,-shift] if preset=="temperature" else [-shift/2,shift,0],np.float32)
        return np.clip(rgb+offsets,0,1)
    if preset=="vibrance":
        hi=rgb.max(axis=2);lo=rgb.min(axis=2)
        sat=(hi-lo)/np.maximum(hi,1e-6)
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)[...,None]
        return np.clip(rgb+(rgb-gray)*(1-sat[...,None])*.5,0,1)
    if preset=="vignette":
        h,w=rgb.shape[:2]
        x=(np.arange(w,dtype=np.float32)-(w-1)/2)/max(w/2,1)
        y=(np.arange(h,dtype=np.float32)-(h-1)/2)/max(h/2,1)
        weight=1-np.clip((y[:,None]**2+x[None,:]**2)/2,0,1)
        return rgb*weight[...,None]
    if preset=="bloom":
        light=np.maximum(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)-threshold,0)/max(1-threshold,1e-6)
        glow=cv2.GaussianBlur(rgb*light[...,None],(0,0),radius)
        return np.clip(rgb+glow,0,1)
    low=cv2.GaussianBlur(rgb,(0,0),radius)
    if preset=="blur":return low
    if preset=="sharpen":return np.clip(rgb+(rgb-low),0,1)
    # Recovered soft high-pass effect, with no Python per-pixel lists.
    return np.clip(.5+rgb-low,0,1)
