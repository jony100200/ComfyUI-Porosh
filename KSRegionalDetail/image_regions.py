"""Shared H3/P-H3 regional crop and composite nodes. No CUDA-specific operations."""
from pathlib import Path
from functools import lru_cache
import math
import torch
import torch.nn.functional as F

def resize(image, h, w):
    return F.interpolate(image.movedim(-1, 1), size=(h, w), mode="bicubic",
                         align_corners=False, antialias=True).movedim(1, -1).clamp(0, 1)

def check_image(image):
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] != 3:
        raise ValueError("One RGB image required")
    return image.detach().to(device="cpu", dtype=torch.float32)

@lru_cache(maxsize=1)
def detector(device):
    import openvino as ov
    path = Path(__file__).parent / "models" / "face-detection-retail-0004.xml"
    if not path.is_file() or not path.with_suffix(".bin").is_file():
        raise RuntimeError("Install the OpenVINO detector XML and BIN in the node models directory.")
    if device != "CPU" and not (device == "GPU" or device.startswith("GPU.")):
        raise ValueError("Select explicit GPU, GPU.n or CPU; no implicit fallback.")
    compiled = ov.Core().compile_model(str(path), device)
    print("[KSRegionalDetail] execution devices:", compiled.get_property("EXECUTION_DEVICES"))
    return compiled

def starts(n, side):
    if n <= side:
        return [0]
    return sorted(set(range(0, n-side, max(1, side*2//3))) | {n-side})

def find_face(image, device, confidence, anchor_x, anchor_y):
    model = detector(device)
    h, w = image.shape[1:3]
    side = max(640, math.ceil(max(h,w)/5))
    regions = [(0,0,w,h)]
    if max(h,w) > side:
        regions += [(x,y,min(x+side,w),min(y+side,h))
                    for y in starts(h,side) for x in starts(w,side)]
    hits = []
    for x,y,x1,y1 in regions:
        data = resize(image[:,y:y1,x:x1],300,300)[..., [2,1,0]]
        data = (data*255).round().movedim(-1,1).contiguous().numpy()
        for _, label, score, a,b,c,d in model([data])[model.output(0)].reshape(-1,7):
            if label != 1 or score < confidence:
                continue
            box = (max(0,x+a*(x1-x)),max(0,y+b*(y1-y)),
                   min(w,x+c*(x1-x)),min(h,y+d*(y1-y)))
            if min(box[2]-box[0],box[3]-box[1]) < 12:
                continue
            distance = math.hypot((box[0]+box[2])/(2*w)-anchor_x,
                                  (box[1]+box[3])/(2*h)-anchor_y)
            hits.append((float(score)-distance,box))
    if not hits:
        raise RuntimeError("No face detected. Select manual ROI and inspect the crop.")
    box = max(hits,key=lambda hit:hit[0])[1]
    print("[KSRegionalDetail] selected face", box)
    return box

def region_crop(image, box, context_factor, size):
    h,w = image.shape[1:3]
    x0,y0,x1,y1 = box
    x0,x1 = max(0,x0),min(w,x1)
    y0,y1 = max(0,y0),min(h,y1)
    bw,bh = x1-x0,y1-y0
    if min(bw,bh) < 4:
        raise ValueError("ROI is outside the image or smaller than four pixels.")
    cx,cy = (x0+x1)/2,(y0+y1)/2
    side = min(max(h,w), max(16,math.ceil(max(bw,bh)*context_factor)))
    # A square context crop with replicate padding handles borders and wide ROIs.
    x,y = round(cx-side/2),round(cy-side/2)
    left,top,right,bottom = max(0,x),max(0,y),min(w,x+side),min(h,y+side)
    patch = image[:,top:bottom,left:right].movedim(-1,1)
    patch = F.pad(patch,(left-x,x+side-right,top-y,y+side-bottom),mode="replicate").movedim(1,-1)
    return resize(patch,size,size), (image,x,y,side,cx-x,cy-y,bw,bh)

class KSRegionCrop:
    @classmethod
    def INPUT_TYPES(cls):
        def frac(default):
            return ("FLOAT",{"default":default,"min":0.0,"max":1.0,"step":0.001})
        return {"required":{"image":("IMAGE",),"mode":(["manual","OpenVINO face"],),
            "device":("STRING",{"default":"GPU"}),"confidence":("FLOAT",{"default":.55,"min":.1,"max":.99}),
            "center_x":frac(.5),"center_y":frac(.5),"width_fraction":frac(.1),"height_fraction":frac(.1),
            "context_factor":("FLOAT",{"default":2.8,"min":1.25,"max":5.0,"step":.05}),
            "working_size":("INT",{"default":1536,"min":512,"max":3072,"step":32})}}
    RETURN_TYPES=("IMAGE","KS_REGION_CONTEXT","INT","INT")
    RETURN_NAMES=("crop","context","width","height")
    FUNCTION="run"
    CATEGORY="KS/Regional Detail"
    def run(self,image,mode,device,confidence,center_x,center_y,width_fraction,height_fraction,context_factor,working_size):
        base=check_image(image)
        h,w=base.shape[1:3]
        if mode=="OpenVINO face":
            box=find_face(base,device,confidence,center_x,center_y)
        else:
            box=((center_x-width_fraction/2)*w,(center_y-height_fraction/2)*h,
                 (center_x+width_fraction/2)*w,(center_y+height_fraction/2)*h)
        crop,context=region_crop(base,box,context_factor,working_size)
        return crop,context,working_size,working_size

class KSRegionStitch:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"refined":("IMAGE",),"context":("KS_REGION_CONTEXT",),
            "shape":(["ellipse","rectangle"],),"expand":("FLOAT",{"default":1.15,"min":1.0,"max":2.0}),
            "feather":("FLOAT",{"default":.3,"min":.05,"max":.9}),
            "strength":("FLOAT",{"default":1.0,"min":0.0,"max":1.0}),
            "enabled":("BOOLEAN",{"default":True})}}
    RETURN_TYPES=("IMAGE","MASK")
    RETURN_NAMES=("image","blend_mask")
    FUNCTION="run"
    CATEGORY="KS/Regional Detail"
    def run(self,refined,context,shape,expand,feather,strength,enabled):
        base,x,y,side,cx,cy,bw,bh=context
        h,w=base.shape[1:3]
        mask=torch.zeros((1,h,w),dtype=base.dtype)
        if not enabled or strength==0:
            return base.clone(),mask
        edit=resize(check_image(refined),side,side)
        yy,xx=torch.meshgrid(torch.arange(side,dtype=torch.float32)+.5,
                             torch.arange(side,dtype=torch.float32)+.5,indexing="ij")
        dx,dy=(xx-cx).abs()/(bw*expand/2),(yy-cy).abs()/(bh*expand/2)
        r=torch.sqrt(dx.square()+dy.square()) if shape=="ellipse" else torch.maximum(dx,dy)
        a=((1-r)/feather).clamp(0,1)
        a=a.square()*(3-2*a)*strength
        edge=torch.minimum(torch.minimum(xx,side-xx),torch.minimum(yy,side-yy))
        a*= (edge/max(1,side*.05)).clamp(0,1)
        l,t,r,b=max(0,x),max(0,y),min(w,x+side),min(h,y+side)
        a=a[t-y:b-y,l-x:r-x]
        edit=edit[:,t-y:b-y,l-x:r-x]
        out=base.clone()
        orig=base[:,t:b,l:r]
        weight=a[None,:,:,None]
        out[:,t:b,l:r]=torch.where(weight>0,torch.lerp(orig,edit,weight),orig)
        mask[:,t:b,l:r]=a
        return out,mask

NODE_CLASS_MAPPINGS={"KSRegionCrop":KSRegionCrop,"KSRegionStitch":KSRegionStitch}
NODE_DISPLAY_NAME_MAPPINGS={"KSRegionCrop":"KS Region Crop (OpenVINO / Manual)",
                           "KSRegionStitch":"KS Region Stitch (CPU)"}


# Sprint 03: explicit-device single-person pose proposals and lazy refinement.
@lru_cache(maxsize=1)
def pose_detector(model_name, device):
    import openvino as ov
    if Path(model_name).name != model_name or not model_name.endswith(".tflite"):
        raise ValueError("Choose a local MoveNet SinglePose .tflite filename, not a path.")
    path = Path(__file__).parent / "models" / model_name
    if not path.is_file():
        raise RuntimeError("MoveNet model missing; see README for official source.")
    if device != "CPU" and not (device == "GPU" or device.startswith("GPU.")):
        raise ValueError("Explicit GPU, GPU.n or CPU required.")
    model = ov.Core().compile_model(str(path), device)
    if len(model.inputs) != 1 or len(model.outputs) != 1:
        raise ValueError("Expected MoveNet SinglePose, one input and one output.")
    shape = tuple(model.input(0).shape)
    if shape not in ((1,192,192,3),(1,256,256,3)):
        raise ValueError("Expected MoveNet NHWC 192 or 256.")
    if tuple(model.output(0).shape) != (1,1,17,3):
        raise ValueError("Expected MoveNet SinglePose 17 y/x/confidence keypoints.")
    dtype = model.input(0).get_element_type().get_type_name()
    if dtype not in ("u8","i32"):
        raise ValueError("Expected unsigned 8-bit or int32 RGB input.")
    print("[KSRegionalDetail] MoveNet device:", model.get_property("EXECUTION_DEVICES"))
    return model, shape[1], dtype

def letterbox_pose(image, size):
    h,w = image.shape[1:3]
    scale = size/max(h,w)
    rh,rw = max(1,round(h*scale)),max(1,round(w*scale))
    top,left = (size-rh)//2,(size-rw)//2
    tensor = resize(image,rh,rw).movedim(-1,1)
    tensor = F.pad(tensor,(left,size-rw-left,top,size-rh-top)).movedim(1,-1)
    return tensor,(h,w,rh,rw,top,left,size)

def restore_pose(points, geometry):
    h,w,rh,rw,top,left,size = geometry
    result = []
    for y,x,confidence in points:
        x,y=(float(x)*size-left)*w/rw,(float(y)*size-top)*h/rh
        confidence=float(confidence)
        if not all(math.isfinite(v) for v in (x,y,confidence)) or not (0<=x<w and 0<=y<h):
            confidence=0.0
        result.append((x,y,confidence))
    return result

def propose_region(points, region, confidence):
    if len(points)!=17:
        raise ValueError("17 COCO body points required.")
    valid=lambda i: points[i][2]>=confidence
    xy=lambda i: points[i][:2]
    def distance(a,b):
        return math.dist(xy(a),xy(b))
    if region in ("left hand","right hand"):
        elbow,wrist=(7,9) if region=="left hand" else (8,10)
        if not (valid(elbow) and valid(wrist)):
            raise ValueError("Wrist/elbow uncertain; use manual region.")
        ex,ey=xy(elbow); wx,wy=xy(wrist)
        length=distance(elbow,wrist)
        if length<5:
            raise ValueError("Forearm too short for reliable hand proposal.")
        cx,cy=wx+.25*(wx-ex),wy+.25*(wy-ey)
        radius=max(12,length*.55)
        return cx-radius,cy-radius,cx+radius,cy+radius
    indices={"face":[0,1,2,3,4],"torso":[5,6,11,12],
             "left leg":[11,13,15],"right leg":[12,14,16]}[region]
    required=3 if region=="face" else len(indices)
    observed=[xy(i) for i in indices if valid(i)]
    if len(observed)<required:
        raise ValueError("Insufficient visible landmarks; use manual region.")
    xs,ys=zip(*observed)
    margin=max(10,.2*max(max(xs)-min(xs),max(ys)-min(ys)))
    return min(xs)-margin,min(ys)-margin,max(xs)+margin,max(ys)+margin

class KSPoseCrop:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"image":("IMAGE",),"region":(["left hand","right hand","face","torso","left leg","right leg"],),
            "model_name":("STRING",{"default":"movenet_thunder.tflite"}),
            "device":("STRING",{"default":"GPU"}),
            "confidence":("FLOAT",{"default":.45,"min":.1,"max":.99,"step":.05}),
            "context_factor":("FLOAT",{"default":2.8,"min":1.25,"max":5.0,"step":.05}),
            "working_size":("INT",{"default":1536,"min":512,"max":3072,"step":32})}}
    RETURN_TYPES=("IMAGE","KS_REGION_CONTEXT","INT","INT")
    RETURN_NAMES=("crop","context","width","height")
    FUNCTION="run"
    CATEGORY="KS/Regional Detail"
    def run(self,image,region,model_name,device,confidence,context_factor,working_size):
        base=check_image(image)
        model,size,dtype=pose_detector(model_name,device)
        tensor,geometry=letterbox_pose(base,size)
        rgb=(tensor*255).round().to(torch.uint8 if dtype=="u8" else torch.int32).contiguous().numpy()
        output=model([rgb])[model.output(0)].reshape(17,3)
        points=restore_pose(output,geometry)
        box=propose_region(points,region,confidence)
        print("[KSRegionalDetail] proposed",region,box)
        crop,context=region_crop(base,box,context_factor,working_size)
        return crop,context,working_size,working_size

def measure_region(context):
    base,x,y,side,cx,cy,bw,bh=context
    h,w=base.shape[1:3]
    l,t=max(0,math.floor(x+cx-bw/2)),max(0,math.floor(y+cy-bh/2))
    r,b=min(w,math.ceil(x+cx+bw/2)),min(h,math.ceil(y+cy+bh/2))
    patch=base[:,t:b,l:r]
    if min(patch.shape[1:3])<4:
        raise ValueError("ROI too small to measure.")
    # Native pixel pitch, normalized luminance. Do not score an enlarged crop.
    lum=patch[0,...,0]*.2126+patch[0,...,1]*.7152+patch[0,...,2]*.0722
    lap=4*lum[1:-1,1:-1]-lum[:-2,1:-1]-lum[2:,1:-1]-lum[1:-1,:-2]-lum[1:-1,2:]
    score=float(lap.var(unbiased=False))
    if not math.isfinite(score):
        raise ValueError("Non-finite image quality score.")
    return min(r-l,b-t),score

class KSSelectiveStitch(KSRegionStitch):
    @classmethod
    def INPUT_TYPES(cls):
        req=super().INPUT_TYPES()["required"]
        req["refined"]=("IMAGE",{"lazy":True})
        del req["enabled"]
        req["policy"]=(["review only","force repair","experimental threshold"],)
        req["minimum_pixels"]=("INT",{"default":96,"min":4,"max":1024})
        req["minimum_sharpness"]=("FLOAT",{"default":.001,"min":0,"max":1,"step":.0001})
        return {"required":req}
    RETURN_TYPES=("IMAGE","MASK","STRING")
    RETURN_NAMES=("image","blend_mask","decision")
    def decision(self,context,strength,policy,minimum_pixels,minimum_sharpness):
        pixels,score=measure_region(context)
        need=strength>0 and (policy=="force repair" or
            (policy=="experimental threshold" and (pixels<minimum_pixels or score<minimum_sharpness)))
        return need,f"{policy}: ROI short side {pixels}px, Laplacian variance {score:.6f}; repair={need}"
    def check_lazy_status(self,refined,context,shape,expand,feather,strength,policy,minimum_pixels,minimum_sharpness):
        need,_=self.decision(context,strength,policy,minimum_pixels,minimum_sharpness)
        return ["refined"] if need and refined is None else []
    def run(self,refined,context,shape,expand,feather,strength,policy,minimum_pixels,minimum_sharpness):
        need,message=self.decision(context,strength,policy,minimum_pixels,minimum_sharpness)
        print("[KSRegionalDetail]",message)
        if need and refined is None:
            raise RuntimeError("Required refinement branch unavailable.")
        image,mask=super().run(refined,context,shape,expand,feather,strength,need)
        return image,mask,message

NODE_CLASS_MAPPINGS.update({"KSPoseCrop":KSPoseCrop,"KSSelectiveStitch":KSSelectiveStitch})
NODE_DISPLAY_NAME_MAPPINGS.update({"KSPoseCrop":"KS Pose Region Crop (OpenVINO MoveNet)",
    "KSSelectiveStitch":"KS Selective Stitch (Lazy Refinement)"})


# Sprint 04: candidate acceptance and optional local reference/hand inspection.
def compare_candidate(original,candidate,mask):
    base,edit=check_image(original),check_image(candidate)
    if base.shape!=edit.shape or tuple(mask.shape)!=tuple(base.shape[:3]):
        raise ValueError("Candidate and mask must match original dimensions.")
    mask=mask.detach().to(device="cpu",dtype=torch.float32)
    if not torch.isfinite(mask).all() or float(mask.min())<0 or float(mask.max())>1:
        raise ValueError("Invalid blend mask.")
    if not torch.isfinite(base).all():
        raise ValueError("Original contains nonfinite pixels.")
    if not torch.isfinite(edit).all() or float(edit.min())<0 or float(edit.max())>1:
        return {"status":"invalid candidate"}
    delta=(base-edit).abs().mean(dim=-1)
    active=mask>0
    if not bool(active.any()):
        return {"status":"unchanged" if torch.equal(base,edit) else "outside mask changed"}
    if not torch.equal(base[~active],edit[~active]):
        return {"status":"outside mask changed"}
    # Measure on native pitch, only where all 5 Laplacian taps are in the mask core.
    core=mask[0]>=.75
    interior=core[1:-1,1:-1]&core[:-2,1:-1]&core[2:,1:-1]&core[1:-1,:-2]&core[1:-1,2:]
    def lap_variance(image):
        lum=image[0,...,0]*.2126+image[0,...,1]*.7152+image[0,...,2]*.0722
        lap=4*lum[1:-1,1:-1]-lum[:-2,1:-1]-lum[2:,1:-1]-lum[1:-1,:-2]-lum[1:-1,2:]
        return float(lap[interior].var(unbiased=False)) if int(interior.sum())>=16 else None
    edge=(mask>0)&(mask<=.25)
    return {"status":"measured","active_pixels":int(active.sum()),
        "original_sharpness":lap_variance(base),"candidate_sharpness":lap_variance(edit),
        "mean_change":float(delta[active].mean()),
        "edge_change":float(delta[edge].mean()) if bool(edge.any()) else None}

def candidate_decision(metrics,policy,max_edge_change,min_sharpness_ratio):
    status=metrics["status"]
    if status!="measured":
        return False,status
    if policy=="hold original":
        return False,"manual review required"
    if policy=="accept reviewed":
        return True,"operator approved"
    before,after=metrics["original_sharpness"],metrics["candidate_sharpness"]
    edge=metrics["edge_change"]
    if edge is None or before is None or after is None:
        return False,"insufficient comparison area"
    if edge>max_edge_change:
        return False,"boundary change exceeded limit"
    if after<before*min_sharpness_ratio:
        return False,"native sharpness decreased"
    return True,"experimental checks passed; semantic review still required"

class KSCandidateGate:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"original":("IMAGE",),"candidate":("IMAGE",),"blend_mask":("MASK",),
            "policy":(["hold original","accept reviewed","experimental screen"],),
            "max_edge_change":("FLOAT",{"default":.04,"min":0,"max":1,"step":.005}),
            "min_sharpness_ratio":("FLOAT",{"default":.8,"min":0,"max":2,"step":.05})}}
    RETURN_TYPES=("IMAGE","STRING","BOOLEAN")
    RETURN_NAMES=("image","report","accepted")
    FUNCTION="run"
    CATEGORY="KS/Regional Detail"
    def run(self,original,candidate,blend_mask,policy,max_edge_change,min_sharpness_ratio):
        import json
        metrics=compare_candidate(original,candidate,blend_mask)
        accepted,reason=candidate_decision(metrics,policy,max_edge_change,min_sharpness_ratio)
        report=json.dumps({"accepted":accepted,"reason":reason,**metrics},allow_nan=False)
        print("[KSRegionalDetail]",report)
        return (candidate if accepted else original),report,accepted

@lru_cache(maxsize=2)
def compile_inspector(name,device):
    import openvino as ov
    if device!="CPU" and not (device=="GPU" or device.startswith("GPU.")):
        raise ValueError("Explicit GPU, GPU.n or CPU required.")
    if Path(name).name!=name or not name.endswith((".xml",".onnx")):
        raise ValueError("Select a model filename from the local models folder.")
    path=Path(__file__).parent/"models"/name
    if not path.is_file():
        raise RuntimeError("Missing inspector model: "+name)
    model=ov.Core().compile_model(str(path),device)
    print("[KSRegionalDetail]",name,model.get_property("EXECUTION_DEVICES"))
    return model

def infer_bgr(model,image,size):
    if tuple(model.input(0).shape)!=(1,3,size,size):
        raise ValueError("Unexpected inspector input shape.")
    x=resize(check_image(image),size,size)[...,[2,1,0]].movedim(-1,1)*255
    return torch.from_numpy(model([x.contiguous().numpy()])[model.output(0)].copy()).float()

def face_reference_vector(image,device):
    # Explicitly selected tight facial crop, not full scene or unknown-person lookup.
    import cv2
    import numpy as np
    image=check_image(image)
    lm=compile_inspector("landmarks-regression-retail-0009.xml",device)
    reid=compile_inspector("face-reidentification-retail-0095.xml",device)
    points=infer_bgr(lm,image,48).reshape(5,2).numpy()
    if not np.isfinite(points).all() or np.any(points<0) or np.any(points>1):
        raise ValueError("Invalid facial landmarks; manually review.")
    if np.linalg.norm(points[0]-points[1])<.1:
        raise ValueError("Unreliable eye spacing; manually review.")
    target=np.array([[.31556875,.461574107],[.682622917,.461574107],
        [.5002625,.640505357],[.349471875,.824691964],[.653436458,.824691964]],np.float32)*128
    h,w=image.shape[1:3]
    src=points*np.array([w,h],np.float32)
    transform,inliers=cv2.estimateAffinePartial2D(src,target,method=cv2.LMEDS)
    if transform is None or inliers is None or int(inliers.sum())<4:
        raise ValueError("Facial alignment uncertain.")
    aligned=cv2.warpAffine(image[0].numpy(),transform,(128,128),borderMode=cv2.BORDER_REPLICATE)
    emb=infer_bgr(reid,torch.from_numpy(aligned)[None],128).flatten()
    if emb.numel()!=256 or not torch.isfinite(emb).all() or float(emb.norm())<1e-8:
        raise ValueError("Invalid reference embedding.")
    return F.normalize(emb,dim=0)

class KSCharacterReferenceCompare:
    OUTPUT_NODE=True
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"reference_crop":("IMAGE",),"original_crop":("IMAGE",),
            "candidate_crop":("IMAGE",),"device":("STRING",{"default":"GPU"})}}
    RETURN_TYPES=("FLOAT","FLOAT","STRING")
    RETURN_NAMES=("original_similarity","candidate_similarity","report")
    FUNCTION="run"
    CATEGORY="KS/Regional Detail"
    def run(self,reference_crop,original_crop,candidate_crop,device):
        ref=face_reference_vector(reference_crop,device)
        a=float(ref@face_reference_vector(original_crop,device))
        b=float(ref@face_reference_vector(candidate_crop,device))
        report=f"Fictional character reference similarity: original={a:.4f}, candidate={b:.4f}, delta={b-a:+.4f}. Review pose/lighting; no automatic identity verdict."
        print("[KSRegionalDetail]",report)
        return a,b,report

def decode_hand_simcc(x,y):
    if tuple(x.shape)!=(1,21,512) or tuple(y.shape)!=(1,21,512):
        raise ValueError("Expected RTMPose Hand5 SimCC 21x512 per axis.")
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Non-finite hand landmarks.")
    sx,ix=x[0].max(dim=-1); sy,iy=y[0].max(dim=-1)
    return torch.stack([ix.float()/2,iy.float()/2,torch.minimum(sx,sy)],dim=-1)

class KSHandLandmarks:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"hand_crop":("IMAGE",),"model_name":("STRING",{"default":"rtmpose_hand5.onnx"}),
            "device":("STRING",{"default":"GPU"}),"min_score":("FLOAT",{"default":.3,"min":0,"max":1,"step":.05})}}
    RETURN_TYPES=("IMAGE","STRING","INT")
    RETURN_NAMES=("overlay","landmarks_report","reliable_points")
    FUNCTION="run"
    CATEGORY="KS/Regional Detail"
    def run(self,hand_crop,model_name,device,min_score):
        import cv2,json
        base=check_image(hand_crop)
        model=compile_inspector(model_name,device)
        if tuple(model.input(0).shape)!=(1,3,256,256) or len(model.outputs)!=2:
            raise ValueError("Expected official RTMPose Hand5 raw SimCC ONNX export.")
        # Aspect-preserving letterbox; user supplies a tight hand crop.
        tensor,geometry=letterbox_pose(base,256)
        rgb=tensor.movedim(-1,1)*255
        mean=rgb.new_tensor([123.675,116.28,103.53])[None,:,None,None]
        std=rgb.new_tensor([58.395,57.12,57.375])[None,:,None,None]
        result=model([((rgb-mean)/std).contiguous().numpy()])
        names={port.get_any_name():port for port in model.outputs}
        if "simcc_x" not in names or "simcc_y" not in names:
            raise ValueError("Model outputs must be named simcc_x and simcc_y; select compatible export.")
        points=decode_hand_simcc(torch.from_numpy(result[names["simcc_x"]]),torch.from_numpy(result[names["simcc_y"]]))
        h,w,rh,rw,top,left,_=geometry
        canvas=(base[0].numpy()*255).round().astype("uint8").copy()
        records=[]
        for px,py,s in points.tolist():
            x,y=(px-left)*w/rw,(py-top)*h/rh
            valid=s>=min_score and 0<=x<w and 0<=y<h
            records.append({"x":round(x,2),"y":round(y,2),"score":round(s,5),"reliable":bool(valid)})
            if valid:
                cv2.circle(canvas,(int(x),int(y)),max(2,min(h,w)//100),(40,220,70),-1)
        count=sum(p["reliable"] for p in records)
        report=json.dumps({"reliable_points":count,"points":records,"warning":"Predicted landmarks are not a finger-count or anatomy verdict."})
        return torch.from_numpy(canvas).float()[None]/255,report,count

NODE_CLASS_MAPPINGS.update({"KSCandidateGate":KSCandidateGate,
    "KSCharacterReferenceCompare":KSCharacterReferenceCompare,"KSHandLandmarks":KSHandLandmarks})
NODE_DISPLAY_NAME_MAPPINGS.update({"KSCandidateGate":"KS Candidate Quality Gate",
    "KSCharacterReferenceCompare":"KS Character Reference Comparison (OpenVINO)",
    "KSHandLandmarks":"KS Hand Landmark Inspection (OpenVINO)"})
