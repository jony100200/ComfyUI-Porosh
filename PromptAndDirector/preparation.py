"""Small input utilities for explicit, deterministic production setup."""
import hashlib
import math
from pathlib import Path
import re
if __package__:
    from ..core.media_budget import budget_report
else:  # standalone batch-planner import
    from core.media_budget import budget_report

MAX_TEXT=65536
IMAGE_EXT={".png",".jpg",".jpeg",".webp"}

def prompt_text(mode,description,style,camera,sound,music):
    fields=(description,style,camera,sound,music)
    if any(len(x)>MAX_TEXT for x in fields):raise ValueError("Prompt field too long")
    if not description.strip():raise ValueError("Enter a description")
    if mode=="literal":return description
    parts=[x for x in (style.strip(),camera.strip(),description.strip()) if x]
    body="\n".join(parts)
    if mode=="image":return body
    if mode!="H3 base video":raise ValueError("Unknown prompt profile")
    # Avoid double wrapping already structured prompts.
    if any(line.lstrip().startswith(("integrated_multimodal_description:", "overall_soundscape:", "non_diegetic_music:")) for line in body.split("\n")):
        raise ValueError("Already structured prompt: use literal mode")
    if not re.match(r"^\[Shot\s+\d+\]",body):body="[Shot 1] "+body
    return ("integrated_multimodal_description: "+body+"\n\noverall_soundscape: "+
            (sound.strip() or "N/A")+"\n\nnon_diegetic_music: "+(music.strip() or "N/A"))

class KSPromptPrepare:
    CATEGORY="KS/00 Prepare"
    RETURN_TYPES=("STRING",)
    RETURN_NAMES=("prompt",)
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"mode":(["literal","image","H3 base video"],),
            **{k:("STRING",{"default":"","multiline":True}) for k in ("description","style","camera","sound","music")}}}
    def run(self,mode,description,style,camera,sound,music):
        return (prompt_text(mode,description,style,camera,sound,music),)

def inside(root,relative):
    root=Path(root).resolve(strict=True)
    rel=Path(relative)
    if rel.is_absolute() or rel.drive or ".." in rel.parts:
        raise ValueError("Use an input-relative path, without parent traversal")
    p=(root/rel).resolve(strict=True)
    if not p.is_relative_to(root):raise ValueError("Path escaped input directory")
    return p

def folder_files(root,folder):
    root=Path(root).resolve(strict=True)
    base=inside(root,folder)
    if not base.is_dir():raise ValueError("Select a folder inside ComfyUI input")
    # Only enumerate direct children; never load the folder into a tensor batch.
    candidates=[]
    for p in base.iterdir():
        if p.suffix.lower() in IMAGE_EXT and p.is_file():
            if not p.resolve().is_relative_to(root):raise ValueError("Reference escapes input root")
            candidates.append(p)
            if len(candidates)>5000:raise ValueError("Too many references; split folder")
    return sorted(candidates,key=lambda p:(p.name.casefold(),p.name))

def selected(root,folder,index):
    files=folder_files(root,folder)
    if not 0<=index<len(files):raise ValueError(f"Reference index out of range (0..{len(files)-1})")
    p=files[index]
    side=p.with_suffix(".txt")
    if side.exists():
        side=inside(root,str(side.relative_to(Path(root).resolve())))
        with side.open("rb") as f:b=f.read(MAX_TEXT+1)
        if len(b)>MAX_TEXT:raise ValueError("Prompt sidecar exceeds 64 KiB")
        prompt=b.decode("utf-8-sig")
    else:prompt=""
    return p,prompt,len(files)

class KSReferenceFolder:
    CATEGORY="KS/00 Prepare"
    RETURN_TYPES=("IMAGE","STRING","STRING","INT")
    RETURN_NAMES=("reference","prompt_sidecar","relative_path","count")
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"folder":("STRING",{"default":"references"}),"index":("INT",{"default":0,"min":0,"max":4999})}}
    @classmethod
    def IS_CHANGED(cls,folder,index):
        import folder_paths
        root=Path(folder_paths.get_input_directory()).resolve()
        p,prompt,n=selected(root,folder,index)
        h=hashlib.sha256()
        h.update(str(p.relative_to(root)).encode());h.update(str(n).encode());h.update(prompt.encode())
        with p.open("rb") as f:
            for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
        return h.hexdigest()
    def run(self,folder,index):
        import folder_paths
        import numpy as np
        import torch
        from PIL import Image,ImageOps
        root=Path(folder_paths.get_input_directory()).resolve()
        p,prompt,n=selected(root,folder,index)
        with Image.open(p) as im:
            if im.width*im.height>16_777_216:raise ValueError("Reference exceeds 16 MP; resize first")
            if getattr(im,"n_frames",1)!=1:raise ValueError("Use a still reference image")
            a=np.asarray(ImageOps.exif_transpose(im).convert("RGB"),dtype=np.float32)/255.
        return torch.from_numpy(a)[None],prompt,p.relative_to(root).as_posix(),n

def plan_dimensions(width,height,seconds,profile,max_pixels):
    if width<32 or height<32 or max_pixels<1024:raise ValueError("Invalid dimension budget")
    if profile not in ("H3 video 24 fps","image multiple 32"):raise ValueError("Unknown profile")
    scale=min(1.,math.sqrt(max_pixels/(width*height)))
    w=max(32,int(width*scale)//32*32);h=max(32,int(height*scale)//32*32)
    if w*h>max_pixels:raise ValueError("Pixel budget too small for requested aspect")
    if profile=="H3 video 24 fps":
        if not math.isfinite(seconds) or not 1<=seconds<=15:raise ValueError("Video duration must be 1..15 seconds")
        # nearest supported frame count at 24 fps, cap at 15 seconds.
        k=max(1,min(20,math.floor((seconds*24-5)/17+.5)))
        frames=17*k+5;fps=24
    else:frames=1;fps=0
    return w,h,frames,fps

class KSResolutionPlan:
    CATEGORY="KS/00 Prepare"
    RETURN_TYPES=("INT","INT","INT","INT","STRING")
    RETURN_NAMES=("width","height","frames","fps","report")
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"profile":(["H3 video 24 fps","image multiple 32"],),
            "width":("INT",{"default":960,"min":32,"max":4096}),
            "height":("INT",{"default":544,"min":32,"max":4096}),
            "seconds":("FLOAT",{"default":5.,"min":1.,"max":15.,"step":.1}),
            "max_pixels":("INT",{"default":1048576,"min":1024,"max":16777216})}}
    def run(self,profile,width,height,seconds,max_pixels):
        w,h,n,fps=plan_dimensions(width,height,seconds,profile,max_pixels)
        report=f"{profile}: {w} x {h}; {n} frames"
        if fps:report+=f"; {n/fps:.3f} seconds at {fps} fps"
        report+=". "+budget_report(w,h,n)
        return w,h,n,fps,report

NODE_CLASS_MAPPINGS={c.__name__:c for c in (KSPromptPrepare,KSReferenceFolder,KSResolutionPlan)}
NODE_DISPLAY_NAME_MAPPINGS={"KSPromptPrepare":"KS Prompt Prepare","KSReferenceFolder":"KS Reference Folder","KSResolutionPlan":"KS Resolution & Duration"}

# Local package integration uses the existing reference authority and Comfy types.
if __package__:
    from ..ReferenceLibrary import reference_package
else:
    import ReferenceLibrary.reference_package as reference_package
NODE_CLASS_MAPPINGS.update(reference_package.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(reference_package.NODE_DISPLAY_NAME_MAPPINGS)
