"""Streaming scene planner/exporter, shared by CLI and future Porosh node.
No full-video tensor; FFmpeg/ffprobe on PATH. Original media never modified.
"""
from pathlib import Path
import argparse, json, math, re, subprocess, hashlib
from dataclasses import dataclass

def run(args):
    return subprocess.run([str(x) for x in args],check=True,capture_output=True,text=True,encoding="utf-8",errors="replace").stdout

def probe(path):
    d=json.loads(run(["ffprobe","-v","error","-show_format","-show_streams","-of","json",path]))
    if not any(s["codec_type"]=="video" for s in d["streams"]): raise ValueError("No video stream")
    duration=float(d["format"]["duration"])
    if not math.isfinite(duration) or duration<=0: raise ValueError("Unknown duration")
    return d,duration

def detect(path, threshold=.28):
    if not .01<=threshold<=1: raise ValueError("Invalid scene threshold")
    # Scale before computing frame-to-frame scene score; scan every decoded frame.
    cmd=["ffmpeg","-hide_banner","-nostdin","-i",str(path),"-map","0:v:0",
         "-an","-sn","-vf",f"scale=320:-2,select='gt(scene,{threshold})',showinfo",
         "-fps_mode","passthrough","-f","null","-"]
    # Stream diagnostics, retaining only timestamps, not full stderr.
    cuts=[]
    with subprocess.Popen(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True,encoding="utf-8",errors="replace") as proc:
        tail=""
        for line in proc.stderr:
            tail=line
            if "showinfo" in line:
                m=re.search(r"\bpts_time:([-+\d.eE]+)",line)
                if m: cuts.append(float(m.group(1)))
        if proc.wait(): raise RuntimeError("FFmpeg scene scan failed: "+tail.strip())
    return cuts

def split_ranges(duration,cuts,max_seconds=15,min_scene=.4):
    if not math.isfinite(duration) or duration<=0 or not .5<=max_seconds<=120: raise ValueError("Invalid duration or cap")
    boundaries=[0.]
    for t in sorted(set(cuts)):
        if math.isfinite(t) and t-boundaries[-1]>=min_scene and duration-t>=min_scene:
            boundaries.append(t)
    boundaries.append(duration)
    result=[]
    for shot,(a,b) in enumerate(zip(boundaries,boundaries[1:]),1):
        count=math.ceil((b-a)/max_seconds)
        for n in range(count):
            x=round(a+(b-a)*n/count,6)
            y=round(a+(b-a)*(n+1)/count,6)
            result.append(dict(id=len(result)+1,shot=shot,start=x,end=y,duration=round(y-x,6),boundary="scene" if n==0 else "duration",status="pending"))
    return result

TIME=re.compile(r"(\d+):(\d{2}):(\d{2})[,.](\d{3})")
def seconds(t):
    h,m,s,ms=map(int,TIME.fullmatch(t).groups())
    return h*3600+m*60+s+ms/1000
def stamp(t):
    ms=max(0,round(t*1000))
    h,ms=divmod(ms,3600000);m,ms=divmod(ms,60000);s,ms=divmod(ms,1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"
def parse_srt(text):
    cues=[]
    for block in re.split(r"\r?\n\s*\r?\n",text.strip()):
        lines=block.splitlines()
        for i,line in enumerate(lines):
            if "-->" not in line: continue
            times=TIME.findall(line)
            if len(times)!=2: raise ValueError("Unsupported SRT timecode")
            a,b=(int(h)*3600+int(m)*60+int(s)+int(ms)/1000 for h,m,s,ms in times)
            if b>a:cues.append((a,b,"\n".join(lines[i+1:])))
            break
    return cues
def slice_srt(cues,start,end):
    blocks=[]
    for a,b,text in cues:
        x=max(start,a);y=min(end,b)
        if y-x>=.001:
            blocks.append(f"{len(blocks)+1}\n{stamp(x-start)} --> {stamp(y-start)}\n{text}")
    return "\n\n".join(blocks)+("\n" if blocks else "")

def manifest(source,max_seconds=15,threshold=.28,subtitle=None):
    source=Path(source).resolve(strict=True)
    d,dur=probe(source)
    sidecar=Path(subtitle) if subtitle else source.with_suffix(".srt")
    cues=[];subtitle_status="none"
    if sidecar.is_file():
        cues=parse_srt(sidecar.read_text(encoding="utf-8-sig"));subtitle_status=str(sidecar)
    else:
        streams=[s for s in d["streams"] if s["codec_type"]=="subtitle"]
        if streams:
            if streams[0].get("codec_name") in {"subrip","mov_text","ass","ssa","webvtt","text"}:
                cues=parse_srt(run(["ffmpeg","-v","error","-i",source,"-map","0:s:0","-f","srt","-"]));subtitle_status="embedded first text stream"
            else:subtitle_status="unsupported bitmap subtitle; source retained"
    stats=source.stat()
    cuts=detect(source,threshold)
    clips=split_ranges(dur,cuts,max_seconds)
    for c in clips:
        stem=f"clip_{c['id']:05d}"
        c["video"]=stem+".mp4";c["subtitle"]=stem+".srt" if cues else None
        c["subtitle_text"]=slice_srt(cues,c["start"],c["end"])
    return dict(schema=1,source=str(source),source_bytes=stats.st_size,source_mtime_ns=stats.st_mtime_ns,duration=dur,detector="ffmpeg scene score",threshold=threshold,max_seconds=max_seconds,subtitle_source=subtitle_status,candidate_cuts=len(cuts),scene_count=len(set(c["shot"] for c in clips)),clips=clips)

def atomic_json(path,obj):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf-8");tmp.replace(path)

def export(plan,out,limit=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    source=Path(plan["source"]); st=source.stat()
    if st.st_size!=plan["source_bytes"] or st.st_mtime_ns!=plan["source_mtime_ns"]:raise ValueError("Source changed after planning")
    mf=out/"manifest.json"
    if mf.exists():raise FileExistsError("Use a new export directory; existing project preserved")
    atomic_json(mf,plan)
    for c in plan["clips"][:limit]:
        dest=out/c["video"]; temp=out/(dest.stem+".partial.mp4")
        if dest.exists() or temp.exists(): raise FileExistsError(dest)
        run(["ffmpeg","-v","error","-nostdin","-n","-ss",f"{c['start']:.6f}","-i",source,"-t",f"{c['duration']:.6f}",
             "-map","0:v:0","-map","0:a?","-c:v","libx264","-preset","veryfast","-crf","18","-c:a","aac","-b:a","192k","-movflags","+faststart",temp])
        _,actual=probe(temp)
        if abs(actual-c["duration"])>.15:raise RuntimeError(f"Unexpected clip duration: {actual} vs {c['duration']}")
        run(["ffmpeg","-v","error","-xerror","-i",temp,"-f","null","-"])
        temp.replace(dest)
        if c["subtitle"]:(out/c["subtitle"]).write_text(c["subtitle_text"],encoding="utf-8")
        c["status"]="exported";c["actual_duration"]=actual
        atomic_json(mf,plan)
    return mf

def select_clip(plan, clip_id, operation="none", instruction=""):
    """Select a source range without exporting or decoding all the other clips."""
    if operation not in {"none","replace_character","replace_object","replace_background","remove_object","change_action","refine"}:
        raise ValueError("Unsupported edit operation")
    if not isinstance(instruction,str) or len(instruction)>8192:
        raise ValueError("Invalid edit instruction")
    source=Path(plan["source"]).resolve(strict=True)
    stat=source.stat()
    if stat.st_size!=plan["source_bytes"] or stat.st_mtime_ns!=plan["source_mtime_ns"]:
        raise ValueError("Source changed since scene analysis")
    matches=[c for c in plan["clips"] if c["id"]==clip_id]
    if len(matches)!=1:raise ValueError("Unknown or ambiguous clip ID")
    c=matches[0]
    if not 0<=c["start"]<c["end"]<=plan["duration"]+.000001:raise ValueError("Invalid source range")
    return {"schema":1,"source":str(source),"source_bytes":stat.st_size,"source_mtime_ns":stat.st_mtime_ns,"clip_id":clip_id,"shot":c["shot"],"start":c["start"],"end":c["end"],"duration":c["duration"],"subtitles":c["subtitle_text"],"operation":operation,"instruction":instruction,"audio_policy":"preserve_original_unless_explicit_dialogue_edit","status":"selected_not_rendered"}

def main():
    p=argparse.ArgumentParser();p.add_argument("source");p.add_argument("output");p.add_argument("--max-seconds",type=float,default=15);p.add_argument("--threshold",type=float,default=.28);p.add_argument("--subtitle");p.add_argument("--plan-only",action="store_true");p.add_argument("--limit",type=int)
    a=p.parse_args();plan=manifest(a.source,a.max_seconds,a.threshold,a.subtitle)
    out=Path(a.output)
    if a.plan_only:
        out.mkdir(parents=True,exist_ok=True)
        if (out/"manifest.json").exists():raise FileExistsError("Existing manifest")
        atomic_json(out/"manifest.json",plan)
    else:export(plan,out,a.limit)
    print(json.dumps({"duration":plan["duration"],"scenes":plan["scene_count"],"clips":len(plan["clips"]),"max_clip":max(c["duration"] for c in plan["clips"]),"exported":sum(c["status"]=="exported" for c in plan["clips"]),"subtitle":plan["subtitle_source"]}),flush=True)
if __name__=="__main__":main()
