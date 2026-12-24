"""Bounded production helpers. Existing RefPacks remain the source of identity."""
import json
import math
import numpy as np
import torch

MAX_PIXELS=16*1024**2

def parse_json(value):
    if not isinstance(value,str) or len(value.encode("utf-8"))>256*1024:
        raise ValueError("Use a JSON document no larger than 256 KiB")
    return json.loads(value)

def shot_card(document,index,character=None,environment=None):
    obj=parse_json(document)
    if not isinstance(obj,dict) or obj.get("fps",24)!=24:
        raise ValueError("Use a 24fps shot-plan object")
    shots=obj.get("shots")
    if not isinstance(shots,list) or not 1<=len(shots)<=120:
        raise ValueError("Expected 1–120 shots")
    cursor=0; ids=set()
    for shot in shots:
        if not isinstance(shot,dict): raise ValueError("Invalid shot")
        sid=shot.get("id")
        if not isinstance(sid,str) or not sid or sid in ids: raise ValueError("Unique shot IDs required")
        ids.add(sid)
        count=shot.get("edit_frames")
        if type(count) is not int or not 1<=count<=360: raise ValueError("Invalid edit duration")
        if shot.get("edit_in_seconds") is not None and abs(shot["edit_in_seconds"]*24-cursor)>0.001: raise ValueError("Non-contiguous timeline")
        cursor+=count
        if shot.get("edit_out_seconds") is not None and abs(shot["edit_out_seconds"]*24-cursor)>0.001: raise ValueError("Non-contiguous timeline")
    if obj.get("final_frames",cursor)!=cursor: raise ValueError("Final frame count differs")
    if type(index) is not int or not 1<=index<=len(shots): raise ValueError("Shot index out of range")
    shot=shots[index-1]
    prompt=shot.get("prompt")
    if not isinstance(prompt,str) or not prompt.strip(): raise ValueError("Selected shot is a capture/editor insert, not a generation shot")
    frames=shot.get("render_frames",5+17*math.ceil(max(0,shot["edit_frames"]-5)/17))
    if type(frames) is not int or not shot["edit_frames"]<=frames<=362 or (frames-5)%17: raise ValueError("Render frames must cover edit on H3 17k+5 grid")
    packs=[]
    for role,pack in (("character",character),("environment",environment)):
        if pack is None: continue
        for ref_role,_ in pack.sources: pack.get(ref_role) # existing hash validation
        packs.append({"role":role,"name":pack.name,"fingerprint":pack.fingerprint,
                      "references":[r for r,_ in pack.sources]})
    report={"shot":shot,"fps":24,"final_frames":cursor,"reference_packs":packs,
            "status":"planned, requires selected reference inputs and review",
            "note":"No model invoked. Use existing Package Image/Voice/Motion nodes for actual conditioning."}
    return prompt,frames,shot["edit_frames"],json.dumps(report,ensure_ascii=False,allow_nan=False)

class PoroshDirectorShot:
    CATEGORY="Porosh/00 Prepare/Director"
    FUNCTION="run"
    RETURN_TYPES=("STRING","INT","INT","STRING")
    RETURN_NAMES=("prompt","render_frames","edit_frames","shot_receipt")
    DESCRIPTION="Select and validate a film shot from a 24fps manifest; reuse approved character/environment RefPacks without creating another library."
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"shot_plan":("STRING",{"multiline":True,"default":""}),"shot_index":("INT",{"default":1,"min":1,"max":120})},"optional":{"character":("POROSH_REFPACK",),"environment":("POROSH_REFPACK",)}}
    def run(self,shot_plan,shot_index,character=None,environment=None):
        return shot_card(shot_plan,shot_index,character,environment)

def quad(value,w,h):
    q=np.asarray(value,dtype=np.float32)
    if q.shape!=(4,2) or not np.isfinite(q).all() or (q<0).any() or (q>1).any():
        raise ValueError("Use normalized TL,TR,BR,BL points in [0,1]")
    q=q*np.float32([w-1,h-1])
    e=np.roll(q,-1,axis=0)-q
    cross=e[:,0]*np.roll(e[:,1],-1)-e[:,1]*np.roll(e[:,0],-1)
    if (cross<=0).any() or cross.min()<4: raise ValueError("Degenerate or reversed quadrilateral")
    return q

def planar_replace(images,overlay,keys,opacity=1.,feather=.5,protect=None):
    import cv2
    if images.ndim!=4 or images.shape[-1]!=3 or overlay.ndim!=4 or overlay.shape[-1]!=3:
        raise ValueError("RGB BHWC inputs required")
    n,h,w,_=images.shape
    if not 1<=n or n*h*w>MAX_PIXELS or overlay.shape[0] not in (1,n) or overlay.numel()>3*MAX_PIXELS: raise ValueError("Use bounded batches and one or matching overlay frames")
    if min(h,w,*overlay.shape[1:3])<2 or not 0<=opacity<=1 or not 0<=feather<=3: raise ValueError("Invalid dimensions or blending")
    if not isinstance(keys,list) or not 1<=len(keys)<=n: raise ValueError("Supply ordered corner keyframes")
    k=[]
    for item in keys:
        f=item["frame"]
        if type(f) is not int or not 0<=f<n: raise ValueError("Invalid keyframe index")
        k.append((f,quad(item["quad"],w,h)))
    if k[0][0]!=0 or k[-1][0]!=n-1 or any(a[0]>=b[0] for a,b in zip(k,k[1:])): raise ValueError("Keyframes must span the batch")
    im=images.detach().to("cpu",torch.float32); ov=overlay.detach().to("cpu",torch.float32)
    if not all(torch.isfinite(t).all() and t.min()>=0 and t.max()<=1 for t in (im,ov)): raise ValueError("Invalid RGB values")
    if protect is not None:
        protect=protect.detach().to("cpu",torch.float32)
        if protect.ndim==2:protect=protect[None]
        if protect.shape not in ((1,h,w),(n,h,w)) or not torch.isfinite(protect).all() or protect.min()<0 or protect.max()>1: raise ValueError("Invalid protection mask")
    out=im.clone(); applied=torch.zeros((n,h,w),dtype=torch.float32)
    sh,sw=ov.shape[1:3]
    src=np.float32([[0,0],[sw-1,0],[sw-1,sh-1],[0,sh-1]])
    idx=0
    for i in range(n):
        while idx+1<len(k) and i>k[idx+1][0]: idx+=1
        a,q=k[idx]
        if idx+1<len(k):
            b,r=k[idx+1]; q=q+(r-q)*((i-a)/(b-a))
        q=quad(q/np.float32([w-1,h-1]),w,h)
        H=cv2.getPerspectiveTransform(src,q)
        warp=cv2.warpPerspective(ov[0 if len(ov)==1 else i].numpy(),H,(w,h),flags=cv2.INTER_LINEAR)
        alpha=cv2.warpPerspective(np.ones((sh,sw),np.float32),H,(w,h),flags=cv2.INTER_LINEAR)
        inside=np.zeros((h,w),np.uint8);cv2.fillConvexPoly(inside,np.rint(q).astype(np.int32),1)
        if feather>0:alpha=cv2.GaussianBlur(alpha,(0,0),feather)
        alpha=np.clip(alpha,0,1)*inside*opacity
        if protect is not None:alpha*=1-protect[0 if len(protect)==1 else i].numpy()
        mask=torch.from_numpy(alpha); applied[i]=mask
        active=mask>0
        out[i][active]=im[i][active]*(1-mask[active,None])+torch.from_numpy(warp)[active]*mask[active,None]
    return out,applied,json.dumps({"frames":n,"manual_keyframes":len(k),"outside_mask_exact":bool(torch.equal(out[applied==0],im[applied==0])),"status":"review required"})

class PoroshPlanarReplace:
    CATEGORY="Porosh/12 Video Remix/Editor"
    FUNCTION="run"
    RETURN_TYPES=("IMAGE","MASK","STRING")
    RETURN_NAMES=("images","replacement_mask","report")
    DESCRIPTION="Replace exact screen/text/logo content with still or aligned video frames using reviewed corner keys. White protection mask preserves foreground. No generative redraw."
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"images":("IMAGE",),"overlay":("IMAGE",),"corner_keys":("STRING",{"multiline":True,"default":'[{"frame":0,"quad":[[0.2,0.2],[0.8,0.2],[0.8,0.8],[0.2,0.8]]}]'}),"opacity":("FLOAT",{"default":1.,"min":0.,"max":1.}),"feather":("FLOAT",{"default":.5,"min":0.,"max":3.})},"optional":{"protect":("MASK",)}}
    def run(self,images,overlay,corner_keys,opacity,feather,protect=None):
        return planar_replace(images,overlay,parse_json(corner_keys),opacity,feather,protect)

def video_matte(images,rough,checkpoint,device,radius,seed,max_side,pipeline_factory=None):
    """Use one PRX model load per bounded clip batch; source RGB is never modified."""
    from pathlib import Path
    from PIL import Image
    from .alpha_core import trimap_from_alpha
    if images.ndim!=4 or images.shape[-1]!=3 or not images.is_floating_point():raise ValueError("RGB batch required")
    n,h,w,_=images.shape
    if not 1<=n or n*h*w>MAX_PIXELS:raise ValueError("Split into batches of at most 16 Mi pixels")
    if rough.ndim==2:rough=rough[None]
    if rough.shape!=(n,h,w) or not rough.is_floating_point():raise ValueError("One aligned white-is-foreground mask per frame required")
    if not 1<=radius<=16 or not 256<=max_side<=1024:raise ValueError("Invalid PRX controls")
    rgb=images.detach().to("cpu",torch.float32)
    masks=rough.detach().to("cpu",torch.float32)
    if not all(torch.isfinite(t).all() and t.min()>=0 and t.max()<=1 for t in (rgb,masks)):raise ValueError("Invalid image/mask")
    folder=Path(checkpoint)
    if not folder.is_absolute() or not (folder/"model.safetensors").is_file() or not (folder/"config.json").is_file():raise ValueError("Select verified local PRX-7B directory")
    cfg=json.loads((folder/"config.json").read_text(encoding="utf-8-sig"))
    if cfg.get("backbone_type")!="prx":raise ValueError("Only PixelMatte PRX variant is admitted")
    if pipeline_factory is None:
        if device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
        if device=="xpu" and not (hasattr(torch,"xpu") and torch.xpu.is_available()):raise RuntimeError("XPU unavailable")
        # The upstream loader places the entire state on the target device.
        # Admit conservatively; this is not a measured inference guarantee.
        import psutil
        required=(folder/"model.safetensors").stat().st_size+2*1024**3
        if psutil.virtual_memory().available < 3*1024**3:raise RuntimeError("Insufficient host memory reserve")
        if device=="cpu":
            if psutil.virtual_memory().available < required:raise RuntimeError("Insufficient CPU memory for PRX")
        else:
            api=getattr(torch,device)
            if not hasattr(api,"mem_get_info"):raise RuntimeError("Device free memory unavailable; qualify in isolated runtime first")
            if api.mem_get_info()[0]<required:raise RuntimeError("Insufficient free device memory for full PRX and reserve")
        from pixelmatte import PixelMattePipeline
        pipeline_factory=PixelMattePipeline.from_pretrained
    output=masks.clone(); pipe=None; refined=0
    try:
        for i in range(n):
            try:
                from comfy import model_management as mm
                mm.throw_exception_if_processing_interrupted()
            except ImportError:pass
            tri=trimap_from_alpha(masks[i].numpy(),radius)
            if not np.any(tri==128):continue
            if pipe is None:pipe=pipeline_factory(str(folder),device=device)
            image=Image.fromarray(np.rint(rgb[i].numpy()*255).astype(np.uint8),"RGB")
            result=np.asarray(pipe(image,tri,seed=seed,max_long_side=max_side),dtype=np.float32)
            if result.shape!=(h,w) or not np.isfinite(result).all() or result.min()<0 or result.max()>1:raise RuntimeError("Invalid matte result")
            result=np.where(tri==0,0,np.where(tri==255,1,result)).astype(np.float32)
            output[i]=torch.from_numpy(result);refined+=1
    finally:
        del pipe
    return rgb,output,json.dumps({"frames":n,"refined":refined,"model_loads":int(refined>0),"source_rgb_preserved":True,"status":"review required; temporal refinement is a separate existing node"})

class PoroshVideoMatte:
    CATEGORY="Porosh/06 Alpha and Matting"
    FUNCTION="run"
    RETURN_TYPES=("IMAGE","MASK","STRING")
    RETURN_NAMES=("source_rgb","foreground_opacity","report")
    DESCRIPTION="Bounded PRX-7B video matte from aligned rough masks; one load per batch. Connect Alpha Refine Temporal opacity afterward. Requires qualified local PixelMatte runtime."
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"images":("IMAGE",),"rough_opacity":("MASK",),"checkpoint":("STRING",{"default":""}),"device":(["cuda","xpu","cpu"],),"radius":("INT",{"default":3,"min":1,"max":16}),"seed":("INT",{"default":42,"min":0,"max":2147483647}),"max_side":("INT",{"default":1024,"min":256,"max":1024,"step":32})}}
    def run(self,images,rough_opacity,checkpoint,device,radius,seed,max_side):
        return video_matte(images,rough_opacity,checkpoint,device,radius,seed,max_side)

NODE_CLASS_MAPPINGS={c.__name__:c for c in (PoroshDirectorShot,PoroshPlanarReplace,PoroshVideoMatte)}
NODE_DISPLAY_NAME_MAPPINGS={"PoroshDirectorShot":"Porosh Director Shot","PoroshPlanarReplace":"Porosh Exact Planar Replacement","PoroshVideoMatte":"Porosh Video Matte (PRX)"}
