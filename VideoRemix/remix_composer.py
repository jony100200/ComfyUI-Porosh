"""Selective video replacement, with original audio and subtitle timeline preserved.
CFR source only in this initial implementation. Never alter the source.
"""
from pathlib import Path
import json, math, subprocess, tempfile, hashlib
from fractions import Fraction

def probe(path):
    return json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-show_format","-of","json",str(path)],text=True))

def digest(path):
    with open(path,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def compose(source, edits, destination):
    """edits: [{start,end,replacement}] with source-relative times in seconds.
    Re-encode the video only. Preserve original compressed audio when MP4 supports it.
    Replacement duration must match selected span within two frames.
    """
    source=Path(source).resolve(strict=True);destination=Path(destination)
    if destination.exists():raise FileExistsError(destination)
    media=probe(source);v=next(s for s in media["streams"] if s["codec_type"]=="video")
    fps=Fraction(v["avg_frame_rate"])
    if fps<=0 or fps>120 or v["r_frame_rate"]!=v["avg_frame_rate"] or not v.get("nb_frames","").isdigit():
        raise ValueError("Use a verified constant-frame-rate source")
    total=int(v["nb_frames"]);w,h=int(v["width"]),int(v["height"])
    if w%2 or h%2:raise ValueError("Even dimensions required")
    ranges=[];cursor=0
    for item in sorted(edits,key=lambda a:float(a["start"])):
        a,b=(round(float(item[k])*float(fps)) for k in ("start","end"))
        if not cursor<=a<b<=total:raise ValueError("Overlapping or invalid selected range")
        replace=Path(item["replacement"]).resolve(strict=True)
        rm=probe(replace);rv=next(s for s in rm["streams"] if s["codec_type"]=="video")
        duration=float(rv.get("duration") or rm["format"]["duration"])
        if abs(duration-(b-a)/float(fps))>2/float(fps):raise ValueError("Replacement duration mismatch")
        if a>cursor:ranges.append((source,cursor,a))
        ranges.append((replace,0,b-a));cursor=b
    if cursor<total:ranges.append((source,cursor,total))
    if not edits:raise ValueError("No replacement clips selected")
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        temp=Path(temp);parts=[]
        for i,(path,a,b) in enumerate(ranges):
            part=temp/f"part_{i:06}.mp4"
            vf=f"fps={fps},scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,tpad=stop_mode=clone:stop_duration=0.1"
            subprocess.run(["ffmpeg","-v","error","-nostdin","-ss",f"{a/float(fps):.9f}","-i",str(path),"-an","-sn","-vf",vf,"-frames:v",str(b-a),"-c:v","libx264","-preset","veryfast","-crf","18","-pix_fmt","yuv420p",str(part)],check=True)
            actual=next(s for s in probe(part)["streams"] if s["codec_type"]=="video")
            if int(actual["nb_frames"])!=b-a:raise RuntimeError("Frame coverage mismatch")
            parts.append(part)
        manifest=temp/"concat.txt";manifest.write_text("".join(f"file '{p.name}'\n" for p in parts),encoding="utf8")
        result=temp/"complete.mp4"
        subprocess.run(["ffmpeg","-v","error","-nostdin","-f","concat","-safe","1","-i",str(manifest),"-i",str(source),"-map","0:v:0","-map","1:a?","-map","1:s?","-c","copy","-movflags","+faststart",str(result)],check=True)
        final=probe(result);fv=next(s for s in final["streams"] if s["codec_type"]=="video")
        if int(fv["nb_frames"])!=total:raise RuntimeError("Final frame coverage mismatch")
        subprocess.run(["ffmpeg","-v","error","-xerror","-i",str(result),"-f","null","-"],check=True)
        result.replace(destination)
    return {"status":"media_pass","frames":total,"fps":str(fps),"segments":len(ranges),"edited_ranges":len(edits),"sha256":digest(destination),"audio_policy":"original stream copy","subtitle_policy":"original embedded stream copy; sidecar timestamps unchanged"}
