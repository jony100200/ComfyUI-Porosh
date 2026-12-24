"""Source-space outline and shadow; native compositor still places and blends layers."""
import cv2
import numpy as np
from .photo_edit import integer,number
from ..AlphaStudio.alpha_core import MAX_PIXELS

def color(s):
    if not isinstance(s,str) or len(s)!=7 or s[0]!='#':raise ValueError('Expected #RRGGBB')
    return np.array([int(s[i:i+2],16) for i in (1,3,5)],np.float32)/255

def effects(rgba,settings):
    radius=integer(settings,'outline_width',0,0,32)
    strength=number(settings,'shadow_opacity',0,0,1)
    dx=integer(settings,'shadow_x',8,-64,64);dy=integer(settings,'shadow_y',8,-64,64)
    blur=number(settings,'shadow_blur',4,0,16)
    if not radius and not strength:return rgba,0
    pad=max(radius,int(np.ceil(4*blur))+max(abs(dx),abs(dy)) if strength else 0)
    h,w=rgba.shape[:2]
    if (h+2*pad)*(w+2*pad)>MAX_PIXELS:raise ValueError('Layer effects exceed pixel budget')
    src=np.pad(rgba,((pad,pad),(pad,pad),(0,0)))
    a=src[...,3]
    dest=np.zeros_like(src)
    def over(rgb,alpha):
        old=dest[...,3].copy()
        new=alpha+old*(1-alpha)
        premul=rgb*alpha[...,None]+dest[...,:3]*old[...,None]*(1-alpha[...,None])
        dest[...,:3]=np.divide(premul,np.maximum(new[...,None],1e-8))
        dest[...,3]=new
    if strength:
        s=cv2.warpAffine(a,np.float32([[1,0,dx],[0,1,dy]]),(a.shape[1],a.shape[0]))
        if blur:s=cv2.GaussianBlur(s,(0,0),blur,borderType=cv2.BORDER_CONSTANT)
        over(color(settings.get('shadow_color','#000000')),s*strength)
    if radius:
        outline=cv2.dilate(a,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2))
        over(color(settings.get('outline_color','#ffffff')),outline)
    over(src[...,:3],a)
    return np.clip(dest,0,1),pad
