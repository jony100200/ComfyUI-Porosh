"""Lossless integer PNG transport for the CPU editor, with bounded decoding."""
import base64
import struct
import cv2
import numpy as np

PHOTO_MAX_PIXELS=8_388_608
MAX_BODY=96*1024*1024
PNG_MAGIC=b"\x89PNG\r\n\x1a\n"

def decode_bytes(raw,mode="RGBA",max_pixels=PHOTO_MAX_PIXELS):
    if len(raw)<33 or len(raw)>MAX_BODY or raw[:8]!=PNG_MAGIC or raw[12:16]!=b"IHDR":
        raise ValueError("Expected a PNG image")
    w,h=struct.unpack(">II",raw[16:24])
    if not 0<w*h<=max_pixels or max(w,h)>8192:
        raise ValueError("PNG exceeds photo geometry budget")
    a=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_UNCHANGED)
    if a is None or a.shape[:2]!=(h,w) or a.dtype not in (np.uint8,np.uint16):
        raise ValueError("Unsupported PNG")
    scale=65535 if a.dtype==np.uint16 else 255
    if a.ndim==2:
        if mode=="L":return a.astype(np.float32)/scale
        rgb=np.repeat(a[...,None],3,axis=-1)
        alpha=None
    else:
        if a.shape[2] not in (3,4):raise ValueError("Unsupported PNG channels")
        if mode=="L":return a[...,2].astype(np.float32)/scale
        rgb=a[...,[2,1,0]]
        alpha=a[...,3] if a.shape[2]==4 else None
    rgb=rgb.astype(np.float32)/scale
    if mode=="RGB":return rgb
    if mode!="RGBA":raise ValueError("Unsupported mode")
    opacity=np.ones((h,w),np.float32) if alpha is None else alpha.astype(np.float32)/scale
    return np.dstack((rgb,opacity))

def encode_bytes(a,mode="RGBA",bits=16):
    if bits not in (8,16):raise ValueError("PNG precision must be 8 or 16")
    if not np.isfinite(a).all():raise ValueError("Nonfinite pixels")
    if mode=="RGBA":a=a[...,[2,1,0,3]]
    elif mode=="RGB":a=a[...,[2,1,0]]
    elif mode!="L":raise ValueError("Unsupported mode")
    scale=65535 if bits==16 else 255
    arr=np.rint(np.clip(a,0,1)*scale).astype(np.uint16 if bits==16 else np.uint8)
    ok,buf=cv2.imencode(".png",arr,[cv2.IMWRITE_PNG_COMPRESSION,1])
    if not ok:raise ValueError("PNG encoding failed")
    return buf.tobytes()

def decode_png(value,mode,max_pixels=PHOTO_MAX_PIXELS):
    if not isinstance(value,str) or len(value)>MAX_BODY:raise ValueError("Invalid PNG payload")
    return decode_bytes(base64.b64decode(value,validate=True),mode,max_pixels)

def encode_png(a,mode,bits=16):
    return base64.b64encode(encode_bytes(a,mode,bits)).decode("ascii")
