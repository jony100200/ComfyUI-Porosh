"""Small shared helpers for selected-region edits and long take planning.
Reuse upstream algorithms when available. No heavy imports at module load.
"""
def prepare_masked_video(frames, redraw_mask, protect_mask=None):
    """Build gray-filled reference and explicit redraw mask; never edit source in place."""
    import torch
    if frames.ndim!=4 or frames.shape[-1]!=3 or not frames.is_floating_point():
        raise ValueError("Expected RGB THWC")
    if redraw_mask.ndim==2:redraw_mask=redraw_mask[None]
    if redraw_mask.shape[0]==1:redraw_mask=redraw_mask.expand(frames.shape[0],-1,-1)
    if redraw_mask.shape!=frames.shape[:3]:raise ValueError("Mask/frame geometry mismatch")
    if not torch.isfinite(redraw_mask).all():raise ValueError("Nonfinite mask")
    m=redraw_mask.to(frames.device).clamp(0,1)
    if protect_mask is not None:
        if protect_mask.ndim==2:protect_mask=protect_mask[None]
        if protect_mask.shape[0]==1:protect_mask=protect_mask.expand(frames.shape[0],-1,-1)
        if protect_mask.shape!=m.shape or not torch.isfinite(protect_mask).all():raise ValueError("Invalid protection mask")
        m=m*(1-protect_mask.to(frames.device).clamp(0,1))
    return frames*(1-m[...,None])+(.5*m[...,None]),m

def longtake_plan(n24, clip_frames=124, context_frames=22):
    """Call the reviewed upstream planner lazily; validate full output coverage."""
    from importlib import import_module
    from pathlib import Path
    try:from .video_remix_acceleration import root,_package
    except ImportError:from video_remix_acceleration import root,_package
    if not 5<=int(n24)<=24*60*60*24:raise ValueError("Unsupported source length")
    if not 22<=int(clip_frames)<=362 or int(context_frames) not in (5,22,39,56) or context_frames>=clip_frames:
        raise ValueError("Invalid H3 window/context")
    pkg=_package("_porosh_pinned_longtake",root()/"H3-LongTake")
    planner=import_module(pkg.__name__+".longtake_nodes")
    plan=planner.build_plan(int(n24),int(clip_frames),int(context_frames))
    cursor=0
    for c in plan["clips"]:
        if c["src_start"]+c["ctx"]!=cursor or c["new"]<=0 or c["length"]%17!=5:
            raise ValueError("Invalid LongTake coverage")
        cursor+=c["new"]
    if cursor!=n24:raise ValueError("Incomplete LongTake source coverage")
    return plan


def reduce_h3_masks(redraw, protect, groups, protect_wins=False, backend="auto"):
    """Compact exact cell maps + counts. Torch fallback, native only on supported CPU input.
    Returns final cells, conflict cells and six integer counts, not expanded preview.
    """
    import torch
    import torch.nn.functional as F
    if redraw.ndim!=3 or redraw.shape!=protect.shape or min(redraw.shape)<1:
        raise ValueError("Expected identical nonempty THW masks")
    t,h,w=map(int,redraw.shape)
    if h%32 or w%32 or not groups or groups[0][0]!=0 or groups[-1][1]!=t or any(a>=b or a<0 or b>t for a,b in groups) or any(a[1]!=b[0] for a,b in zip(groups,groups[1:])):
        raise ValueError("Invalid H3 canvas or temporal partition")
    if backend not in ("auto","torch","native"):
        raise ValueError("Unknown mask backend")
    # Preserve exact binary semantics; no silent thresholding.
    if redraw.dtype!=torch.bool and not ((redraw==0)|(redraw==1)).all():
        raise ValueError("Redraw mask must be binary")
    if protect.dtype!=torch.bool and not ((protect==0)|(protect==1)).all():
        raise ValueError("Protect mask must be binary")
    if backend=="native":
        import porosh_native
        fn=getattr(porosh_native,"h3_mask_reduce",None)
        if fn is None:raise RuntimeError("Install the qualified Porosh native build")
        a,b,stats=fn(redraw.to(device="cpu",dtype=torch.uint8).contiguous().numpy().tobytes(),protect.to(device="cpu",dtype=torch.uint8).contiguous().numpy().tobytes(),t,h,w,list(groups),protect_wins)
        import numpy as np
        shape=(len(groups),h//32,w//32)
        return torch.from_numpy(np.frombuffer(a,np.uint8).copy().reshape(shape)).bool(),torch.from_numpy(np.frombuffer(b,np.uint8).copy().reshape(shape)).bool(),stats
    # Auto remains the established Torch path until measured native win is accepted.
    def reduce(x):
        spatial=F.max_pool2d(x.float().cpu()[:,None],32,32)[:,0]
        return torch.stack([spatial[a:b].amax(0) for a,b in groups]).bool()
    r,p=reduce(redraw),reduce(protect)
    final=r & ~p if protect_wins else r
    conflicts=r&p
    def pixel_counts(x):
        # Sum integer binary pixels per cell; no expanded full-frame masks.
        x=x.to(device="cpu",dtype=torch.uint8).reshape(t,h//32,32,w//32,32)
        spatial=x.sum((2,4),dtype=torch.int32)
        return torch.stack([spatial[a:b].sum(0,dtype=torch.int64) for a,b in groups])
    rc,pc=pixel_counts(redraw),pixel_counts(protect)
    return final,conflicts,[int(x.sum()) for x in (r,p,conflicts,final,rc*~final,pc*final)]


class PoroshH3EditMask:
    """One compact mask path; native binary reducer is optional and lazy."""
    CATEGORY="Porosh/12 Video Remix/Editor"
    RETURN_TYPES=("LATENT","IMAGE","STRING")
    RETURN_NAMES=("masked_latent","cell_preview","report")
    FUNCTION="apply"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"samples":("LATENT",),"vae":("VAE",),"redraw_mask":("MASK",),"conflict":(["redraw","protect"],),"backend":(["auto","torch","native"],)},"optional":{"protect_mask":("MASK",)}}
    def apply(self,samples,vae,redraw_mask,conflict,backend,protect_mask=None):
        import torch,json
        from importlib import import_module
        import sys,types
        try:from .video_remix_acceleration import root,_LOCK
        except ImportError:from video_remix_acceleration import root,_LOCK
        # Import just the reviewed mask module; never execute upstream HTTP route registration.
        name="_porosh_reframe_mask_only"
        path=str((root()/"ReFrameVideo"/"comfyui"/"ComfyUI-Reframe").resolve(strict=True))
        with _LOCK:
            if name not in sys.modules:
                pkg=types.ModuleType(name);pkg.__path__=[path];sys.modules[name]=pkg
            elif sys.modules[name].__path__!=[path]:
                raise RuntimeError("ReFrame backend changed; restart comparison process")
            upstream=import_module(name+".h3_inpaint_mask")
        r=upstream.binarize(redraw_mask,"redraw_mask").bool()
        p=torch.zeros_like(r) if protect_mask is None else upstream.binarize(protect_mask,"protect_mask").bool()
        if r.shape!=p.shape:raise ValueError("Protection and redraw masks must match")
        t,h,w=r.shape
        geometry,groups=upstream.h3_groups(vae,t)
        z=samples["samples"]
        if z.ndim!=5 or z.shape[0]!=1 or z.shape[1]!=24 or tuple(z.shape[2:])!=(len(groups),h//16,w//16):
            raise ValueError("Mask geometry does not match H3 video latent")
        selected=backend
        if backend=="auto":
            try:
                import porosh_native
                selected="native" if callable(getattr(porosh_native,"h3_mask_reduce",None)) else "torch"
            except ImportError:selected="torch"
        final,both,counts=reduce_h3_masks(r,p,groups,conflict=="protect",selected)
        latent=final.float().repeat_interleave(2,1).repeat_interleave(2,2)
        out=dict(samples);out["noise_mask"]=latent[:,None]
        # Preview at cell resolution, not expanded across every pixel/frame.
        preview=torch.zeros(*final.shape,3)
        preview[final]=torch.tensor([.85,.15,.15])
        preview[both]=torch.tensor([.95,.8,.1])
        report=dict(zip(("redraw_cells","body_cells","conflicting_cells","output_cells","requested_redraw_pixels_suppressed","body_pixels_in_output_mask"),counts))
        report.update(backend=selected,canvas=[w,h],frames=t,frame_groups=groups,vae_geometry=geometry,preview="one image per latent-time group; red redraw, yellow conflict",note="Mask coverage, not VAE pixel-preservation guarantee")
        return out,preview,json.dumps(report)

NODE_CLASS_MAPPINGS={"PoroshH3EditMask":PoroshH3EditMask}
NODE_DISPLAY_NAME_MAPPINGS={"PoroshH3EditMask":"Porosh H3 Edit Mask"}
