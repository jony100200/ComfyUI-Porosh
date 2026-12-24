"""Staged ComfyUI adapter; place alongside ks_scene_splitter.py in a node package.
The core has no ComfyUI dependency and is reusable by an editor or a CLI.
"""
import json
import re
from pathlib import Path
try:
    from . import ks_scene_splitter as core
except ImportError:
    import VideoRemix.ks_scene_splitter as core

def inside(root, relative, must_exist=True):
    root=Path(root).resolve(strict=True)
    rel=Path(relative)
    if not relative or rel.is_absolute() or rel.drive or ".." in rel.parts:
        raise ValueError("Use a relative path inside ComfyUI input")
    path=(root/rel).resolve(strict=must_exist)
    if not path.is_relative_to(root): raise ValueError("Path outside configured directory")
    return path

class PoroshSceneSplitter:
    CATEGORY="Porosh/Video"
    RETURN_TYPES=("STRING","INT","STRING")
    RETURN_NAMES=("manifest_path","clip_count","summary")
    FUNCTION="split"
    OUTPUT_NODE=True
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "video_path":("STRING",{"default":"video.mp4"}),
            "project_name":("STRING",{"default":"scene_split"}),
            "mode":(["plan_only","export_all"],),
            "max_clip_seconds":("FLOAT",{"default":15.0,"min":0.5,"max":120.0,"step":0.5}),
            "scene_threshold":("FLOAT",{"default":0.28,"min":0.01,"max":1.0,"step":0.01}),
        },"optional":{"subtitle_path":("STRING",{"default":""})}}
    def split(self, video_path, project_name, mode, max_clip_seconds, scene_threshold, subtitle_path=""):
        import folder_paths
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}",project_name):
            raise ValueError("Use letters, numbers, underscores or hyphens for project name")
        source=inside(folder_paths.get_input_directory(),video_path)
        if not source.is_file():raise ValueError("Expected input video file")
        subtitle=inside(folder_paths.get_input_directory(),subtitle_path) if subtitle_path else None
        if subtitle is not None and (not subtitle.is_file() or subtitle.suffix.lower()!=".srt"):raise ValueError("Expected SRT subtitle file")
        output_root=Path(folder_paths.get_output_directory()).resolve(strict=True)
        out=(output_root/"porosh_scene_split"/project_name).resolve()
        if not out.is_relative_to(output_root):raise ValueError("Output path outside configured directory")
        if out.exists():raise FileExistsError("Existing project; choose a new project name")
        plan=core.manifest(source,max_clip_seconds,scene_threshold,subtitle)
        if mode=="plan_only":
            out.mkdir(parents=True,exist_ok=False)
            core.atomic_json(out/"manifest.json",plan)
        elif mode=="export_all":core.export(plan,out)
        else:raise ValueError("Unsupported mode")
        result={"source_seconds":plan["duration"],"scene_groups":plan["scene_count"],"clips":len(plan["clips"]),"exported":sum(c["status"]=="exported" for c in plan["clips"]),"subtitles":plan["subtitle_source"]}
        return (str(out/"manifest.json"),len(plan["clips"]),json.dumps(result,ensure_ascii=False))

class PoroshClipSelect:
    CATEGORY="Porosh/Video"
    RETURN_TYPES=("STRING","STRING","FLOAT","FLOAT")
    RETURN_NAMES=("edit_request","source_path","start_seconds","end_seconds")
    FUNCTION="select"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"manifest_path":("STRING",{"forceInput":True}),"clip_id":("INT",{"default":1,"min":1,"max":1000000}),"operation":(["replace_character","replace_object","replace_background","remove_object","change_action","refine","none"],),"instruction":("STRING",{"multiline":True,"default":""})}}
    def select(self,manifest_path,clip_id,operation,instruction):
        import folder_paths
        root=Path(folder_paths.get_output_directory()).resolve(strict=True)
        p=Path(manifest_path).resolve(strict=True)
        if not p.is_relative_to(root) or p.name!="manifest.json" or p.stat().st_size>32*1024**2:
            raise ValueError("Expected a bounded scene manifest in ComfyUI output")
        plan=json.loads(p.read_text(encoding="utf-8"))
        source=Path(plan["source"]).resolve(strict=True)
        if not source.is_relative_to(Path(folder_paths.get_input_directory()).resolve(strict=True)):
            raise ValueError("Source is outside ComfyUI input")
        selected=core.select_clip(plan,clip_id,operation,instruction)
        return (json.dumps(selected,ensure_ascii=False),selected["source"],selected["start"],selected["end"])

NODE_CLASS_MAPPINGS={"PoroshSceneSplitter":PoroshSceneSplitter,"PoroshClipSelect":PoroshClipSelect}
NODE_DISPLAY_NAME_MAPPINGS={"PoroshSceneSplitter":"Porosh Scene Splitter (Video to Clips)","PoroshClipSelect":"Porosh Select Clip for Edit"}

class PoroshLoadSelectedClip:
    """Decode only the chosen range. Never export or decode unrelated shots."""
    CATEGORY="Porosh/Video"
    RETURN_TYPES=("IMAGE","AUDIO","STRING")
    RETURN_NAMES=("frames","audio","edit_request")
    FUNCTION="load"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"edit_request":("STRING",{"forceInput":True}),"width":("INT",{"default":640,"min":32,"max":1920,"step":32}),"height":("INT",{"default":368,"min":32,"max":1920,"step":16}),"max_frames":("INT",{"default":124,"min":1,"max":362})}}
    def load(self,edit_request,width,height,max_frames):
        import subprocess,math,torch,numpy as np,folder_paths
        if len(edit_request)>128*1024:raise ValueError("Edit request too large")
        req=json.loads(edit_request)
        source=Path(req["source"]).resolve(strict=True)
        if not source.is_relative_to(Path(folder_paths.get_input_directory()).resolve(strict=True)):raise ValueError("Source outside input")
        st=source.stat()
        if st.st_size!=req["source_bytes"] or st.st_mtime_ns!=req["source_mtime_ns"]:raise ValueError("Source changed")
        a,b=float(req["start"]),float(req["end"])
        if not math.isfinite(a+b) or not 0<=a<b or not 1<=max_frames<=362:raise ValueError("Invalid clip range")
        if not 32<=width<=1920 or not 32<=height<=1920 or width*height*max_frames*12>1024**3:raise ValueError("Selected frame tensor exceeds 1 GiB; reduce size or frames")
        duration=min(b-a,max_frames/24)
        common=["ffmpeg","-v","error","-nostdin","-ss",f"{a:.6f}","-i",str(source),"-t",f"{duration:.6f}"]
        raw=subprocess.check_output(common+["-map","0:v:0","-an","-vf",f"fps=24,scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2","-frames:v",str(max_frames),"-pix_fmt","rgb24","-f","rawvideo","-threads","1","-"])
        if not raw or len(raw)%(width*height*3):raise ValueError("No complete frames")
        frames=torch.from_numpy(np.frombuffer(raw,np.uint8).copy().reshape(-1,height,width,3)).float().div_(255)
        del raw
        media,_=core.probe(source)
        if any(s["codec_type"]=="audio" for s in media["streams"]):
            pcm=subprocess.check_output(common+["-map","0:a:0","-vn","-ac","2","-ar","48000","-f","f32le","-"])
            waveform=torch.from_numpy(np.frombuffer(pcm,np.float32).copy().reshape(-1,2).T.copy())[None]
        else:
            waveform=torch.zeros(1,2,round(len(frames)/24*48000))
        req.update({"loaded_frames":len(frames),"loaded_end":a+len(frames)/24,"loaded_fps":24,"audio_sample_rate":48000})
        return frames,{"waveform":waveform,"sample_rate":48000},json.dumps(req,ensure_ascii=False)

NODE_CLASS_MAPPINGS["PoroshLoadSelectedClip"]=PoroshLoadSelectedClip
NODE_DISPLAY_NAME_MAPPINGS["PoroshLoadSelectedClip"]="Porosh Load Selected Clip"
