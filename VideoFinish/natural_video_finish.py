"""Non-generative single-shot video finish. Reuses Porosh region tracking and portrait detail."""
from __future__ import annotations
import json, math, hashlib, subprocess, time
from pathlib import Path
from fractions import Fraction
from uuid import uuid4
import cv2
import numpy as np

PROFILES = {
    "neutral": [0,.135,.32,.515,.72,.89,.99],
    "daylight": [0,.135,.325,.52,.73,.9,.99],
    "warm interior": [0,.15,.345,.545,.745,.9,.99],
    "morning": [0,.16,.36,.555,.745,.9,.99],
    "night": [0,.128,.315,.51,.72,.89,.99],
}
_X=[0,.12,.3,.5,.72,.9,1]

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def probe(path):
    p=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json",str(path)]))
    v=next(s for s in p["streams"] if s["codec_type"]=="video")
    w,h=int(v["width"]),int(v["height"])
    fps=Fraction(v["avg_frame_rate"]);n=int(v["nb_frames"])
    if not (16<=w and 16<=h and w*h<=4_194_304 and 1<=n<=600 and 1<=fps<=60 and fps==Fraction(v["r_frame_rate"])):
        raise ValueError("Expected bounded constant-frame-rate single shot, <=600 frames, <=4Mi pixels")
    if w%2 or h%2:raise ValueError("Video dimensions must be even")
    return w,h,fps,n,any(s["codec_type"]=="audio" for s in p["streams"])

def audio_hash(path):
    return subprocess.check_output(["ffmpeg","-v","error","-i",str(path),"-map","0:a:0","-c","copy","-f","hash","-hash","sha256","-"]).decode().strip()

def frames(path,w,h,scale=False):
    args=["ffmpeg","-v","error","-i",str(path),"-map","0:v:0"]
    if scale:args+=["-vf",f"scale={w}:{h}"]
    p=subprocess.Popen(args+["-f","rawvideo","-pix_fmt","rgb24","-"],stdout=subprocess.PIPE)
    try:
        while True:
            b=p.stdout.read(w*h*3)
            if not b:break
            if len(b)!=w*h*3:raise RuntimeError("Short decoded frame")
            yield np.frombuffer(b,np.uint8).reshape(h,w,3)
        if p.wait():raise RuntimeError("Decode failed")
    finally:
        p.stdout.close()
        if p.poll() is None:p.kill();p.wait()

def box(mask):
    return np.asarray(cv2.boundingRect(np.uint8(mask>.5)),np.float32)
def center(b):return b[:2]+b[2:]*.5

def track_masks(source,pw,ph,interrupt):
    from .region_tracking import _step
    front=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
    side=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_profileface.xml")
    if front.empty():raise RuntimeError("Local face detector unavailable")
    previous=mask=last=None;masks=[];records=[]
    stream=frames(source,pw,ph,True)
    try:
        for i,rgb in enumerate(stream):
            interrupt()
            gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);status="missing";confidence=0.
            if previous is not None and mask is not None:
                result,status,confidence=_step(previous,gray,mask)
                mask=result[0] if result is not None else None
            if i%4==0 or mask is None:
                g=cv2.equalizeHist(gray)
                opts=dict(scaleFactor=1.08,minNeighbors=5,minSize=(max(20,pw//13),max(20,pw//13)))
                candidates=[np.array(b,np.float32) for b in front.detectMultiScale(g,**opts)]
                # Profiles are only a fallback. Restrict to the central upper subject region.
                if not candidates and not side.empty():
                    candidates=[np.array(b,np.float32) for b in side.detectMultiScale(g,**opts)]
                    candidates += [np.array([pw-x-w,y,w,h],np.float32) for x,y,w,h in side.detectMultiScale(cv2.flip(g,1),**opts)]
                candidates=[b for b in candidates if .12*pw<center(b)[0]<.88*pw and .12*ph<center(b)[1]<.52*ph and b[2]<.58*pw]
                if last is not None:
                    candidates=[b for b in candidates if np.linalg.norm(center(b)-center(last))<max(.15*pw,last[2]*.9) and .52<b[2]/last[2]<1.9]
                # Prefer the established face position, with bounded candidate search.
                if candidates:
                    b=max(candidates,key=lambda a:a[2] if last is None else -np.linalg.norm(center(a)-center(last)))
                    x,y,w,h=b
                    fresh=np.zeros((ph,pw),np.float32)
                    cv2.ellipse(fresh,(round(x+w*.5),round(y+h*.52)),(max(1,round(w*.43)),max(1,round(h*.46))),0,0,360,1,-1)
                    if mask is None:mask=fresh;status="detected";confidence=1.
                    else:
                        overlap=np.sum((mask>.5)&(fresh>.5))/max(1,np.sum((mask>.5)|(fresh>.5)))
                        if overlap>.35:mask=.65*mask+.35*fresh;status="reseed";confidence=1.
                    last=box(mask)
            if mask is not None:last=box(mask)
            masks.append(None if mask is None else np.rint(mask*255).astype(np.uint8))
            records.append({"frame":i,"status":status,"confidence":float(confidence),"active":mask is not None})
            previous=gray
    finally:
        stream.close()
    return masks,records

def finish(source,dest,profile="neutral",grade_strength=1.,face_strength=.8,interrupt=lambda:None):
    source,dest=Path(source),Path(dest)
    if source.resolve()==dest.resolve() or dest.exists():raise ValueError("Refuse overwrite")
    if profile not in PROFILES or any(not math.isfinite(v) or not 0<=v<=1 for v in (grade_strength,face_strength)):raise ValueError("Invalid finish controls")
    W,H,fps,n,has_audio=probe(source);before=digest(source);start=time.monotonic()
    ratio=min(1.,640/max(W,H));pw,ph=round(W*ratio),round(H*ratio)
    if pw*ph*n>128*1024**2:raise ValueError("Tracking mask budget exceeded")
    masks,records=track_masks(source,pw,ph,interrupt) if face_strength else ([None]*n,[])
    if len(masks)!=n:raise RuntimeError("Unexpected frame count")
    # Freeze grade over the shot: no per-frame auto-level flicker.
    curve=np.interp(np.linspace(0,1,4096),_X,PROFILES[profile]).astype(np.float32)
    curve_2d=curve.reshape(1,4096)
    lut_div255=(np.arange(256,dtype=np.float32)/np.float32(255.0))
    rgb=np.empty((H,W,3),dtype=np.float32)
    v=np.empty((H,W,3),dtype=np.float32)
    tmp=np.empty((H,W,3),dtype=np.float32)
    lum=np.empty((H,W),dtype=np.float32)
    d_lum=np.empty((H,W),dtype=np.float32)
    mapped=np.empty((H,W),dtype=np.float32)
    zeros=np.zeros((H,W),dtype=np.float32)
    out_u8=np.empty((H,W,3),dtype=np.uint8)
    clip_a=np.empty((H,W,3),dtype=bool)
    clip_b=np.empty((H,W,3),dtype=bool)
    target=dest.with_name(dest.stem+"."+uuid4().hex[:10]+".tmp.mp4")
    enc=subprocess.Popen(["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(fps),"-i","-","-i",str(source),"-map","0:v:0","-map","1:a:0?","-c:v","libx264","-preset","fast","-crf","18","-pix_fmt","yuv420p","-c:a","copy","-threads","4","-movflags","+faststart",str(target)],stdin=subprocess.PIPE)
    delta=[];clip=[];count=0
    stream=frames(source,W,H)
    try:
        for i,frame in enumerate(stream):
            interrupt()
            cv2.LUT(frame,lut_div255,dst=rgb)
            cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY,dst=lum)
            cv2.multiply(lum,4095.0,dst=d_lum)
            cv2.remap(curve_2d,d_lum,zeros,cv2.INTER_NEAREST,dst=mapped)
            cv2.subtract(mapped,lum,dst=d_lum)
            cv2.multiply(d_lum,grade_strength,dst=d_lum)
            cv2.cvtColor(d_lum,cv2.COLOR_GRAY2RGB,dst=tmp)
            cv2.add(rgb,tmp,dst=v)
            cv2.threshold(v,1.0,1.0,cv2.THRESH_TRUNC,dst=v)
            cv2.threshold(v,0.0,0.0,cv2.THRESH_TOZERO,dst=v)
            if masks[i] is not None:
                ramp=sum(m is not None for m in masks[max(0,i-2):i+3])/len(masks[max(0,i-2):i+3])
                m=cv2.resize(masks[i].astype(np.float32)/255,(W,H),interpolation=cv2.INTER_LINEAR)
                m=cv2.GaussianBlur(m,(0,0),max(2.,W/105))*ramp*face_strength
                x,y,w,h=cv2.boundingRect(np.uint8(m>.008))
                if w and h:
                    x0,y0=max(0,x-16),max(0,y-16);x1,y1=min(W,x+w+16),min(H,y+h+16)
                    roi=v[y0:y1,x0:x1].copy();mm=m[y0:y1,x0:x1]
                    L=cv2.cvtColor(roi,cv2.COLOR_RGB2GRAY)
                    low=cv2.GaussianBlur(L,(0,0),1.15);mid=cv2.GaussianBlur(L,(0,0),3.2);wide=cv2.GaussianBlur(L,(0,0),8)
                    fine=L-low;band=low-mid;gate=1/(1+8*np.abs(cv2.Laplacian(L,cv2.CV_32F)))
                    change=np.clip((.42*fine+.23*band)*gate,-.018,.018)
                    gloss=np.maximum(wide-.68,0)*.11
                    fill=np.maximum(.5-wide,0)*(.16 if profile=="morning" else .08)
                    roi=np.clip(roi+(change-gloss+fill)[...,None]*mm[...,None],0,1)
                    from ..PortraitFinish.portrait_core import retouch
                    roi,_=retouch(roi.astype(np.float32),mm.astype(np.float32),"local_contrast",.18,2.5)
                    v[y0:y1,x0:x1]=roi
            cv2.absdiff(v,rgb,dst=tmp)
            ms=cv2.mean(tmp)
            delta.append(float(np.float32((ms[0]+ms[1]+ms[2])/3.0)))
            np.greater_equal(v,0.999,out=clip_a)
            np.less(frame,255,out=clip_b)
            np.logical_and(clip_a,clip_b,out=clip_a)
            clip.append(float(np.count_nonzero(clip_a)/clip_a.size))
            cv2.convertScaleAbs(v,dst=out_u8,alpha=255.0,beta=0.0)
            enc.stdin.write(memoryview(out_u8));count+=1
        enc.stdin.close()
        if enc.wait()!=0 or count!=n:raise RuntimeError("Encode/frame count failed")
        if probe(target)!=(W,H,fps,n,has_audio):raise RuntimeError("Output video metadata changed")
        if has_audio and audio_hash(source)!=audio_hash(target):raise RuntimeError("Audio changed")
        if digest(source)!=before:raise RuntimeError("Source changed")
        subprocess.run(["ffmpeg","-v","error","-xerror","-i",str(target),"-f","null","-"],check=True)
        target.rename(dest)
    finally:
        stream.close()
        if enc.poll() is None:
            enc.kill();enc.wait()
        if not enc.stdin.closed:enc.stdin.close()
        if target.exists():target.unlink()
    return {"status":"decode_verified","source_sha256":before,"output_sha256":digest(dest),"profile":profile,"grade_strength":grade_strength,"face_strength":face_strength,"frames":n,"fps":str(fps),"resolution":[W,H],"tracking_active_frames":sum(m is not None for m in masks),"mean_rgb_change":float(np.mean(delta)),"new_clipped_channel_fraction":float(np.mean(clip)),"audio_stream_preserved":has_audio,"seconds":round(time.monotonic()-start,2),"tracking":records,"note":"Single-subject shot; visual review required. No generated texture, face replacement or geometry changes."}

class PoroshNaturalVideoFinish:
    CATEGORY="Porosh/05 Colour and Finishing/Video"
    DESCRIPTION="CPU-only single-shot video finishing. Fixed tone curve, optional tracked face detail and shine suppression, original audio stream copy. Review masks and result; no generation."
    RETURN_TYPES=("STRING","STRING")
    RETURN_NAMES=("video_path","receipt")
    FUNCTION="run"
    OUTPUT_NODE=True
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"input_video":("STRING",{"default":"video/shot.mp4"}),"profile":(list(PROFILES),),"grade_strength":("FLOAT",{"default":1.,"min":0.,"max":1.,"step":.05}),"face_strength":("FLOAT",{"default":.8,"min":0.,"max":1.,"step":.05})}}
    def run(self,input_video,profile,grade_strength,face_strength):
        import folder_paths
        from comfy.model_management import throw_exception_if_processing_interrupted
        base=Path(folder_paths.get_input_directory()).resolve()
        source=(base/input_video).resolve()
        if not source.is_relative_to(base) or not source.is_file() or source.suffix.lower() not in (".mp4",".mov",".mkv"):
            raise ValueError("Choose video inside ComfyUI input directory")
        out=Path(folder_paths.get_output_directory())/"Porosh_Video_Finish";out.mkdir(exist_ok=True)
        dest=out/(source.stem+"_"+uuid4().hex[:10]+".mp4")
        report=finish(source,dest,profile,grade_strength,face_strength,throw_exception_if_processing_interrupted)
        report["file"]=str(dest)
        dest.with_suffix(".json").write_text(json.dumps(report,indent=2),encoding="utf8")
        return str(dest),json.dumps(report,allow_nan=False)

NODE_CLASS_MAPPINGS={"PoroshNaturalVideoFinish":PoroshNaturalVideoFinish}
NODE_DISPLAY_NAME_MAPPINGS={"PoroshNaturalVideoFinish":"Natural Video Finish (CPU)"}
