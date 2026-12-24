"""Explicit graph-to-editor handoff using lossless PNG and ComfyUI asset folders."""
from pathlib import Path
import re
from uuid import uuid4
import hashlib
import torch
import numpy as np
from .photo_io import encode_bytes,decode_bytes,PHOTO_MAX_PIXELS,MAX_BODY
from .photo_edit import rgb_photo,validate_photo,mask_value
from ..AlphaStudio.alpha_nodes import _opacity

SUBFOLDER="porosh_photo"
TOKEN=re.compile(r"^[a-f0-9]{32}$")

def location(root,token,suffix):
    if not isinstance(token,str) or TOKEN.fullmatch(token) is None:
        raise ValueError("Expected a Photo Studio transfer ID")
    root=Path(root).resolve()
    folder=(root/SUBFOLDER).resolve()
    if not folder.is_relative_to(root):raise ValueError("Invalid transfer folder")
    folder.mkdir(parents=True,exist_ok=True)
    path=(folder/(token+suffix+".png")).resolve()
    if not path.is_relative_to(folder):raise ValueError("Invalid transfer file")
    return path

def arrays(image,foreground_opacity=None,selection=None):
    embedded=None
    if image.ndim==4 and image.shape[0]==1 and image.shape[-1]==4:
        embedded=image[...,3];image=image[...,:3]
    rgb=rgb_photo(image)
    opacity=foreground_opacity if foreground_opacity is not None else embedded
    a=np.ones(rgb.shape[:2],np.float32) if opacity is None else _opacity(opacity,rgb.shape[:2])
    validate_photo(rgb,a)
    m=mask_value(None if selection is None else _opacity(selection,rgb.shape[:2]),a.shape)
    return rgb,a,m

def write_transfer(root,rgba,selection):
    token=uuid4().hex
    files=[]
    try:
        for suffix,arr,mode in (("",rgba,"RGBA"),("_mask",selection,"L")):
            path=location(root,token,suffix)
            payload=encode_bytes(arr,mode,16)
            with path.open("xb") as f:
                files.append(path);f.write(payload)
    except BaseException:
        for p in files:p.unlink(missing_ok=True)
        raise
    return token

def read_transfer(root,token):
    p=location(root,token,"");m=location(root,token,"_mask")
    if not p.is_file() or not m.is_file() or p.stat().st_size>MAX_BODY or m.stat().st_size>MAX_BODY:
        raise ValueError("Photo Studio transfer missing or exceeds byte budget")
    rgba=decode_bytes(p.read_bytes());sel=decode_bytes(m.read_bytes(),"L")
    validate_photo(rgba[...,:3],rgba[...,3]);mask_value(sel,rgba.shape[:2])
    return rgba,sel

class PoroshPhotoSend:
    CATEGORY="Porosh/05 Photo Studio"
    DESCRIPTION="Send a graph image and optional foreground opacity/selection to Photo Studio. Explicit graph execution creates a temporary 16-bit PNG pair."
    OUTPUT_NODE=True
    RETURN_TYPES=()
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"image":("IMAGE",)},"optional":{"foreground_opacity":("MASK",),"selection":("MASK",)}}
    def run(self,image,foreground_opacity=None,selection=None):
        import folder_paths
        rgb,a,m=arrays(image,foreground_opacity,selection)
        token=write_transfer(folder_paths.get_temp_directory(),np.dstack((rgb,a)),m)
        return {"ui":{"porosh_photo":[{"token":token,"width":a.shape[1],"height":a.shape[0]}],
                      "images":[{"filename":token+".png","subfolder":SUBFOLDER,"type":"temp"}]}}

class PoroshPhotoReceive:
    CATEGORY="Porosh/05 Photo Studio"
    DESCRIPTION="Read a saved Photo Studio transfer from the ComfyUI input folder. Foreground opacity white=keep; selection white=edit."
    RETURN_TYPES=("IMAGE","MASK","IMAGE","MASK")
    RETURN_NAMES=("rgb","foreground_opacity","rgba","selection")
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):return {"required":{"transfer_id":("STRING",{"default":""})}}
    @classmethod
    def IS_CHANGED(cls,transfer_id):
        import folder_paths
        try:
            paths=[location(folder_paths.get_input_directory(),transfer_id,s) for s in ("","_mask")]
            return str([(p.stat().st_size,p.stat().st_mtime_ns) for p in paths])
        except (OSError,ValueError):return float("nan")
    def run(self,transfer_id):
        import folder_paths
        rgba,sel=read_transfer(folder_paths.get_input_directory(),transfer_id)
        t=torch.from_numpy(rgba)[None]
        return t[...,:3],t[...,3],t,torch.from_numpy(sel)[None]

NODE_CLASS_MAPPINGS={c.__name__:c for c in (PoroshPhotoSend,PoroshPhotoReceive)}
NODE_DISPLAY_NAME_MAPPINGS={"PoroshPhotoSend":"Send to Photo Studio","PoroshPhotoReceive":"Receive from Photo Studio"}
