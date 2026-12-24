"""Sequential batch photo delivery; no overwrite, one shared edit core."""
from __future__ import annotations
import json
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps

from ..AlphaStudio.alpha_core import MAX_PIXELS
from .photo_edit import apply_recipe, parse_recipe

EXTENSIONS={".png",".jpg",".jpeg",".webp",".bmp",".tif",".tiff"}

def within(root,relative):
    root=Path(root).resolve()
    path=(root/relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Folder must be within the configured directory")
    return path

def load_photo(path):
    with Image.open(path) as im:
        if not 0<im.width*im.height<=MAX_PIXELS or getattr(im,"n_frames",1)!=1:
            raise ValueError("Expected one still photo within 4 Mi pixels")
        return np.array(ImageOps.exif_transpose(im).convert("RGBA"),np.float32)/255

def load_mask(path,shape):
    with Image.open(path) as im:
        if (im.height,im.width)!=shape or getattr(im,"n_frames",1)!=1:
            raise ValueError("Mask must align to the oriented photo")
        return np.array(im.convert("L"),np.float32)/255

def validate_batch(recipe,policy):
    ops=parse_recipe(recipe)
    if policy not in ("whole image","per-file masks"):
        raise ValueError("Select an explicit batch selection policy")
    for op in ops:
        if op.get("op") in ("portrait_detail","tone_match","clone","select_rect","select_wand","crop"):
            raise ValueError("Recipe requires per-image coordinates or reference inputs; use individual jobs")
        if policy=="whole image" and op.get("op") in ("repair","portrait_retouch","cutout"):
            raise ValueError("This operation requires a per-file mask")
    return ops

def deliver_batch(source,out_root,recipe,policy="whole image",mask_dir=None,max_files=128,
                  fmt="PNG",interrupt=lambda:None):
    validate_batch(recipe,policy)
    if type(max_files) is not int or not 1<=max_files<=256:raise ValueError("Batch size 1..256")
    if fmt not in ("PNG","JPEG","WEBP"):raise ValueError("Unsupported export")
    source=Path(source).resolve();out_root=Path(out_root).resolve()
    if not source.is_dir():raise ValueError("Select an existing input folder")
    if policy=="per-file masks" and (mask_dir is None or not Path(mask_dir).is_dir()):
        raise ValueError("Per-file mask folder required")
    paths=sorted((p for p in source.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS and p.resolve().is_relative_to(source)),key=lambda p:p.name.casefold())
    if not paths:raise ValueError("No supported still images")
    if len(paths)>max_files:raise ValueError(f"{len(paths)} images exceed configured batch cap {max_files}")
    out_root.mkdir(parents=True,exist_ok=True)
    run=out_root/("photo_"+uuid4().hex[:16]);run.mkdir(exist_ok=False)
    report={"version":1,"status":"running","policy":policy,"format":fmt,"total":len(paths),"results":[]}
    def persist():
        tmp=run/"receipt.tmp";tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8");tmp.replace(run/"receipt.json")
    persist()
    try:
        for idx,p in enumerate(paths):
            interrupt()
            t=time.perf_counter()
            row={"input":p.name}
            try:
                rgba=load_photo(p)
                a=rgba[...,3];mask=None
                if policy=="per-file masks":
                    # Full input filename avoids collisions across extensions.
                    mp=within(mask_dir,p.name+".mask.png")
                    mask=load_mask(mp,a.shape)
                rgb,a,_=apply_recipe(rgba[...,:3],a,recipe,mask)
                suffix={"PNG":".png","JPEG":".jpg","WEBP":".webp"}[fmt]
                filename=f"{idx+1:04d}_{p.stem}{suffix}"
                dest=run/filename
                if fmt=="JPEG":
                    data=rgb*a[...,None]+1-a[...,None];mode="RGB";kwargs={"quality":95}
                else:
                    data=np.dstack((rgb,a));mode="RGBA";kwargs={"lossless":True,"exact":True} if fmt=="WEBP" else {}
                im=Image.fromarray(np.rint(data.clip(0,1)*255).astype(np.uint8),mode)
                with dest.open("xb") as f:im.save(f,format=fmt,**kwargs)
                row.update(status="pass",output=filename,size=[a.shape[1],a.shape[0]])
            except (ValueError,OSError,TypeError,KeyError) as exc:
                row.update(status="fail",error=str(exc)[:300])
            row["seconds"]=round(time.perf_counter()-t,4)
            report["results"].append(row);persist()
        report["status"]="passed" if all(x["status"]=="pass" for x in report["results"]) else "partial"
    except BaseException:
        report["status"]="interrupted";persist();raise
    persist()
    return run,report

class PoroshPhotoBatch:
    CATEGORY="Porosh/05 Photo Studio"
    DESCRIPTION="Run one recipe sequentially on a ComfyUI input subfolder. Optional matching per-file masks; unique output folder and receipt. No source overwrite."
    RETURN_TYPES=("STRING","STRING")
    RETURN_NAMES=("output_folder","receipt")
    FUNCTION="run"
    OUTPUT_NODE=True
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "input_subfolder":("STRING",{"default":"photos"}),
            "recipe":("STRING",{"multiline":True,"default":'{"version":1,"ops":[]}'}),
            "selection_policy":(["whole image","per-file masks"],),
            "mask_subfolder":("STRING",{"default":"photo_masks"}),
            "format":(["PNG","JPEG","WEBP"],),
            "max_files":("INT",{"default":128,"min":1,"max":256}),
        }}
    @classmethod
    def IS_CHANGED(cls,**kwargs):return float("nan")
    def run(self,input_subfolder,recipe,selection_policy,mask_subfolder,format,max_files):
        import folder_paths
        from comfy.model_management import throw_exception_if_processing_interrupted
        source=within(folder_paths.get_input_directory(),input_subfolder)
        masks=within(folder_paths.get_input_directory(),mask_subfolder) if selection_policy=="per-file masks" else None
        dest=within(folder_paths.get_output_directory(),"Porosh_Photo_Batches")
        run,report=deliver_batch(source,dest,recipe,selection_policy,masks,max_files,format,throw_exception_if_processing_interrupted)
        return str(run),json.dumps(report,allow_nan=False)

NODE_CLASS_MAPPINGS={"PoroshPhotoBatch":PoroshPhotoBatch}
NODE_DISPLAY_NAME_MAPPINGS={"PoroshPhotoBatch":"Photo Batch (CPU)"}
