"""Opt-in Video Remix acceleration adapters.

No optional backend import, network access, model scan or allocation at registration.
A developer configures POROSH_REMIX_BACKEND_ROOT to the pinned, reviewed source tree.
The public production registry should enable these only after full-render qualification.
"""
from pathlib import Path
import importlib
import importlib.util
import os
import sys
import threading
import hashlib
import json

_LOCK=threading.RLock()
_CACHE={}
_PINS={
    "codecopsd_minimax_h3_ref2va.safetensors":(2620463888,"6836d3496613f806e2c3bd69b81e267c9f8741a0bb9ef24ad1ea3692ed1b79c8"),
    "steppe_h3_video_259M_4step.safetensors":(519826696,"1cf8f2460b16106a50d7d87d0640bc1f5e0c6a74612ce6e9a2f11dada689d31c"),
}
def root():
    value=os.environ.get("POROSH_REMIX_BACKEND_ROOT")
    if not value:raise RuntimeError("Configure the local pinned Porosh Remix backend root; no automatic downloads.")
    return Path(value).resolve(strict=True)

def weight(name):
    base=root(); p=(base/"weights"/name).resolve(strict=True)
    if not p.is_relative_to(base) or p.stat().st_size!=_PINS[name][0]:
        raise ValueError("Unexpected backend weight file")
    key=(str(p),p.stat().st_mtime_ns,p.stat().st_size)
    with _LOCK:
        if key not in _CACHE:
            with p.open("rb") as f:h=hashlib.file_digest(f,"sha256").hexdigest()
            if h!=_PINS[name][1]:raise ValueError("Backend checkpoint SHA256 mismatch")
            _CACHE[key]=True
    return p

def _package(name,path):
    """Load only the explicitly configured local package under a private name."""
    path=path.resolve(strict=True)
    key=(name,str(path))
    with _LOCK:
        if key in _CACHE:return _CACHE[key]
        if name in sys.modules:raise RuntimeError("Backend name already occupied; restart isolated qualification process")
        spec=importlib.util.spec_from_file_location(name,path/"__init__.py",submodule_search_locations=[str(path)])
        if spec is None or spec.loader is None:raise ImportError(path)
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module
        try:spec.loader.exec_module(module)
        except Exception:
            for k in list(sys.modules):
                if k==name or k.startswith(name+"."):sys.modules.pop(k,None)
            raise
        _CACHE[key]=module
        return module

def codec_backend():
    base=root()
    # Reader was installed into an isolated target, not the global Comfy environment.
    deps=base/"isolated_linux_deps"
    if sys.platform.startswith("linux") and deps.is_dir() and str(deps) not in sys.path:
        sys.path.append(str(deps))
    pkg=_package("_porosh_pinned_codec",base/"CodecOPSD"/"comfyui")
    return tuple(importlib.import_module(pkg.__name__+"."+part) for part in ("codecopsd_glue","patch","nodes"))

def steppe_backend():
    return _package("_porosh_pinned_steppe",root()/"Steppe")

def attach_video_keep(conditioning, frames, *, drop_rate=0.66, codec=None):
    """Preserve native H3 text conditioning and identity stills; prune only video rows."""
    import torch,time
    from comfy_extras.nodes_minimax_h3 import _resize
    if not .05<=float(drop_rate)<=.90:raise ValueError("Video drop rate outside experimental range")
    if frames.ndim!=4 or frames.shape[-1]!=3 or not 22<=frames.shape[0]<=362 or not frames.is_floating_point():
        raise ValueError("Expected bounded THWC RGB float video at 24 fps")
    if codec is None:raise ValueError("Pinned reader required")
    outputs=[];summary=None;mask_cache={}
    for context,meta in conditioning:
        refs=meta.get("minimax_refs")
        if not isinstance(refs,list):raise ValueError("Native H3 reference payload required")
        indices=[i for i,r in enumerate(refs) if r.get("kind") in ("video","video_audio")]
        if len(indices)!=1:raise ValueError("Exactly one native video reference required")
        if any(r.get("codecopsd") is not None for r in refs):raise ValueError("Already pruned conditioning")
        i=indices[0];ref=refs[i];z=ref.get("latent")
        if z is None or z.ndim!=5 or z.shape[1]!=24:raise ValueError("Expected H3 reference latent")
        t,h,w=(int(ref[k]) for k in ("latent_t","latent_h","latent_w"))
        if tuple(z.shape[2:])!=(t,h,w) or (t-2)%5 or t<7 or h%2 or w%2:
            raise ValueError("Unexpected native H3 latent geometry")
        n=(t-2)//5*17+5
        if frames.shape[0]<n:raise ValueError("Reference video is shorter than encoded latent")
        key=(n,h,w)
        if key not in mask_cache:
            start=time.perf_counter()
            x=_resize(frames[:n],w*16,h*16,"disabled")
            rgb=x.detach().float().clamp(0,1).mul(255).round().to(torch.uint8).permute(0,3,1,2).contiguous()
            keep=codec.prune(rgb,"video",codec.MINIMAX_H3,float(drop_rate),vlm=False,overrides={"video":{"select":"exact"}}).keep
            expected=(t,h//2,w//2)
            if tuple(keep.shape)!=expected or keep.dtype!=torch.bool or not bool(keep.any()):
                raise ValueError("Codec mask does not match native packed reference geometry")
            mask_cache[key]=(keep.flatten().cpu().clone(),time.perf_counter()-start,expected)
        mask,elapsed,shape=mask_cache[key]
        newrefs=[dict(r) for r in refs];newrefs[i]["codecopsd"]={"keep":mask,"text_rows":None}
        summary={"profile":"native_molmo_dit_only","reference_shape":list(shape),"kept":int(mask.sum()),"total":mask.numel(),"drop":1-float(mask.float().mean()),"mask_seconds":elapsed,"vlm_drop":False}
        out=dict(meta);out["minimax_refs"]=newrefs;out["codecopsd"]=dict(summary)
        outputs.append([context,out])
    if not outputs:raise ValueError("Empty conditioning")
    return outputs,summary

class PoroshReferenceOptimizer:
    """Two coupled outputs ensure that masks and the paired adapter enter the same graph."""
    CATEGORY="Porosh/Video/Experimental"
    RETURN_TYPES=("MODEL","CONDITIONING","STRING")
    RETURN_NAMES=("model","positive","receipt")
    FUNCTION="optimize"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"model":("MODEL",),"positive":("CONDITIONING",),"reference_video":("IMAGE",),"enabled":("BOOLEAN",{"default":False}),"drop_percent":("INT",{"default":66,"min":5,"max":90}),"strength":("FLOAT",{"default":1.0,"min":0.1,"max":1.0,"step":.05}),"attention":(["dense","sol_experimental"],{"default":"dense"})}}
    def optimize(self,model,positive,reference_video,enabled=False,drop_percent=66,strength=1.0,attention='dense'):
        if not enabled:return (model,positive,'{"status":"bypass"}')
        import comfy.patcher_extension
        dm=model.model.diffusion_model
        if type(dm).__name__!="MiniMaxH3Model" or len(dm.blocks)!=50:
            raise ValueError("Expected native H3 50-block diffusion model")
        to=model.model_options.get("transformer_options",{})
        if to.get("patches_replace",{}).get("dit"):
            raise ValueError("Existing DiT block replacements conflict with CodecOPSD; do not silently overwrite")
        # Upstream BlockPatch implements attention itself and bypasses patched attn.forward.
        # Until a composed implementation is qualified, prohibit combining these patches.
        object_keys=tuple(getattr(model,"object_patches",{}))
        if any(k.startswith("diffusion_model.") and (k.endswith(".forward") or k.endswith("._forward")) for k in object_keys):
            raise ValueError("Existing H3 forward/Sol patches would be bypassed by CodecOPSD; test a separate dense control")
        glue,patch,backend=codec_backend()
        if (problem:=glue.reader_problem()):raise RuntimeError(problem)
        result,receipt=attach_video_keep(positive,reference_video,drop_rate=drop_percent/100,codec=glue.gazer)
        lora,patcher,meta=backend._load_lora(str(weight("codecopsd_minimax_h3_ref2va.safetensors")),float(strength),len(dm.blocks))
        if attention=="sol_experimental":
            sol_root=os.environ.get("POROSH_REMIX_SOL_ROOT")
            if not sol_root:raise RuntimeError("Configure POROSH_REMIX_SOL_ROOT for the reviewed local Sol package")
            sol_pkg=_package("_porosh_pinned_sol",Path(sol_root))
            sol=importlib.import_module(sol_pkg.__name__+".minimax")
            bridge=importlib.import_module(".remix_sol_bridge",__package__) if __package__ else importlib.import_module("remix_sol_bridge")
            clone=bridge.install(model,patch,sol,lora,patcher)
        elif attention=="dense":
            clone=model.clone()
            clone.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,"codecopsd",patch.DropWrapper())
            for i in range(len(dm.blocks)):
                clone.set_model_patch_replace(patch.BlockPatch(lora,patcher,i),"dit","double_block",i)
        else:raise ValueError("Unknown attention mode")
        receipt.update({"status":"experimental_ready_for_sampling","adapter_strength":strength,"attention":attention})
        return clone,result,json.dumps(receipt)

class PoroshLatentEnhance:
    CATEGORY="Porosh/Video/Experimental"
    RETURN_TYPES=("LATENT",)
    FUNCTION="upscale"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"video_latent":("LATENT",),"enabled":("BOOLEAN",{"default":False}),"steps":("INT",{"default":2,"min":1,"max":4}),"seed":("INT",{"default":0,"min":0,"max":0xffffffffffffffff})}}
    def upscale(self,video_latent,enabled=False,steps=2,seed=0):
        if not enabled:return (video_latent,)
        import torch,comfy.model_management as mm
        samples=video_latent["samples"]
        if samples.is_nested or samples.ndim!=5 or samples.shape[1]!=24:
            raise ValueError("Separate the H3 AV latent and connect only its video latent")
        pkg=steppe_backend();nodes=importlib.import_module(pkg.__name__+".nodes")
        path=weight("steppe_h3_video_259M_4step.safetensors")
        # Use upstream Comfy memory-managed implementation, without auto-downloads.
        up=nodes.load_upscaler_file(str(path),nodes.resolve_dtype("auto"))
        up.model.tiling="auto";up.model.free_memory=mm.get_free_memory
        return nodes.run_upscale(nodes.SteppeModel(up),video_latent,nodes.UpscaleSettings(spatial=True,temporal=False,hff=-1,guidance=1,steps=int(steps),seed=int(seed)))

NODE_CLASS_MAPPINGS={"PoroshReferenceOptimizer":PoroshReferenceOptimizer,"PoroshLatentEnhance":PoroshLatentEnhance}
NODE_DISPLAY_NAME_MAPPINGS={"PoroshReferenceOptimizer":"Porosh Reference Optimizer (Experimental)","PoroshLatentEnhance":"Porosh Latent Enhance (Experimental)"}
