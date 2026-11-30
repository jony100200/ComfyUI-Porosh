"""Exact dense media storage estimates; never an inference-memory prediction."""
MIB=1024**2

def media_budget(width,height,frames,scale=2,budget_mib=768):
    if any(type(v) is not int or v<=0 for v in (width,height,frames,scale,budget_mib)):
        raise ValueError("Positive integer geometry, scale and budget required")
    if width>16384 or height>16384 or frames>100000 or scale>4 or budget_mib>65536:
        raise ValueError("Geometry or budget outside supported bounds")
    pixels=width*height
    frame_bytes=pixels*3*4
    source_bytes=frame_bytes*frames
    enhanced_bytes=source_bytes*scale*scale
    mask_bytes=pixels*frames*4
    # Reference planning assumes source and upscaled RGB batches coexist.
    simultaneous=source_bytes+enhanced_bytes
    budget=budget_mib*MIB
    per_pair=frame_bytes*(1+scale*scale)
    return {"width":width,"height":height,"frames":frames,"scale":scale,
            "source_rgb_f32_bytes":source_bytes,"enhanced_rgb_f32_bytes":enhanced_bytes,
            "source_mask_f32_bytes":mask_bytes,"source_plus_enhanced_bytes":simultaneous,
            "budget_bytes":budget,"fits_rgb_pair":simultaneous<=budget,
            "max_frames_for_rgb_pair":budget//per_pair,
            "limitations":"Dense logical tensor storage only. Excludes models, latents, allocator, workspaces, caches, decode/encode and other copies. Not a VRAM or host RAM admission guarantee."}

def budget_report(width,height,frames,budget_mib=768):
    b=media_budget(width,height,frames,2,budget_mib)
    pair=b["source_plus_enhanced_bytes"]/MIB
    cap=b["max_frames_for_rgb_pair"]
    msg=(f"Float32 RGB: source {b['source_rgb_f32_bytes']/MIB:.1f} MiB; "
         f"2x output {b['enhanced_rgb_f32_bytes']/MIB:.1f} MiB; "
         f"coexisting source + 2x output {pair:.1f} MiB. "
         f"Source mask adds {b['source_mask_f32_bytes']/MIB:.1f} MiB if used. ")
    if not b["fits_rgb_pair"]:
        msg+=f"Above {budget_mib} MiB RGB-pair budget; plan at most {cap} frames per chunk (or lower resolution), where the workflow supports streaming. "
    else:msg+=f"RGB pair fits {budget_mib} MiB planning budget; no automatic geometry change. "
    return msg+b["limitations"]
