"""Streaming delivery resize, optional luma sharpening and verified audio copy."""
import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import time

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def probe(path):
    result=subprocess.run(["ffprobe","-v","error","-count_frames","-show_entries","stream=codec_type,codec_name,width,height,avg_frame_rate,nb_read_frames,duration,start_time:format=duration","-of","json",str(path)],capture_output=True,text=True,check=True)
    return json.loads(result.stdout)

def audio_hash(path,metadata):
    if not any(s["codec_type"]=="audio" for s in metadata["streams"]):return []
    result=subprocess.run(["ffmpeg","-v","error","-nostdin","-threads","1","-i",str(path),"-map","0:a","-c","copy","-f","streamhash","-hash","sha256","-"],capture_output=True,text=True,check=True)
    return result.stdout.strip().splitlines()

def verify(src,audio,dst,w,h,expected_hash,actual_hash):
    sv=next(s for s in src["streams"] if s["codec_type"]=="video")
    dv=next(s for s in dst["streams"] if s["codec_type"]=="video")
    sa=[s for s in audio["streams"] if s["codec_type"]=="audio"]
    da=[s for s in dst["streams"] if s["codec_type"]=="audio"]
    def duration_match(a,b):
        try:return abs(float(a["duration"])-float(b["duration"]))<=.15
        except (KeyError,ValueError,TypeError):return False
    checks={"frame_count":sv.get("nb_read_frames") not in (None,"N/A") and sv["nb_read_frames"]==dv.get("nb_read_frames"),
            "dimensions":(dv["width"],dv["height"])==(w,h),
            "video_duration":duration_match(sv,dv),
            "audio_codecs":[s["codec_name"] for s in sa]==[s["codec_name"] for s in da],
            "audio_duration":len(sa)==len(da) and all(duration_match(a,b) for a,b in zip(sa,da)),
            "audio_payload_hash":expected_hash==actual_hash and len(expected_hash)==len(sa)}
    return checks

def deliver(source,output,width=1920,height=1080,sharp=.25,threads=2,audio_source=None):
    source=pathlib.Path(source);output=pathlib.Path(output);audio_source=pathlib.Path(audio_source) if audio_source else source
    report_path=output.with_suffix(output.suffix+".json")
    if not source.is_file() or not audio_source.is_file() or output.exists() or report_path.exists() or output.resolve() in (source.resolve(),audio_source.resolve()):
        raise ValueError("Sources must exist and output/report must be new paths")
    if any(x<16 or x>4096 or x%2 for x in (width,height)) or not 0<=sharp<=1 or not 1<=threads<=8:
        raise ValueError("Use even dimensions 16..4096, sharp 0..1, threads 1..8")
    if output.suffix.lower() not in (".mp4",".mkv"):raise ValueError("Output must be .mp4 or .mkv")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):raise RuntimeError("Existing ffmpeg and ffprobe required")
    if not output.parent.is_dir():raise ValueError("Create output directory first")
    src=probe(source);aud=src if audio_source==source else probe(audio_source)
    if not any(x["codec_type"]=="video" for x in src["streams"]):raise ValueError("No source video stream")
    if audio_source!=source and not any(x["codec_type"]=="audio" for x in aud["streams"]):raise ValueError("Explicit audio source contains no audio")
    source_hash=sha(source);audio_source_hash=source_hash if audio_source==source else sha(audio_source)
    expected=audio_hash(audio_source,aud)
    w,h=width,height
    vf=f"scale={w}:{h}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    if sharp:vf+=f",unsharp=5:5:{sharp}:5:5:0"
    with tempfile.TemporaryDirectory(prefix=".ks-delivery-",dir=output.parent) as td:
        temp=pathlib.Path(td)/("video"+output.suffix)
        cmd=["ffmpeg","-hide_banner","-loglevel","error","-nostdin","-n","-threads",str(threads),"-i",str(source)]
        if audio_source!=source:cmd+=["-threads",str(threads),"-i",str(audio_source)]
        cmd+=["-map","0:v:0","-map",("1:a" if audio_source!=source else "0:a?"),"-filter_threads",str(threads),"-vf",vf,"-c:v","libx264","-threads",str(threads),"-preset","fast","-crf","17","-pix_fmt","yuv420p","-fps_mode","passthrough","-c:a","copy",str(temp)]
        t=time.perf_counter();subprocess.run(cmd,check=True);elapsed=time.perf_counter()-t
        dst=probe(temp);actual=audio_hash(temp,dst)
        checks=verify(src,aud,dst,w,h,expected,actual)
        if not all(checks.values()):raise RuntimeError("Delivery verification failed: "+json.dumps(checks))
        if sha(source)!=source_hash or (audio_source!=source and sha(audio_source)!=audio_source_hash):raise RuntimeError("Source changed during delivery")
        report={"schema_version":1,"method":"FFmpeg Lanczos + optional luma unsharp; audio stream copy; no AI",
                "elapsed_seconds":elapsed,"source_sha256":source_hash,"audio_source_sha256":audio_source_hash,
                "output_sha256":sha(temp),"source":src,"audio_source":aud,"output":dst,
                "settings":{"width":w,"height":h,"sharp":sharp,"threads":threads,"crf":17,"preset":"fast"},
                "audio_stream_hashes":actual,"checks":checks,"frame_count_dimensions_audio_codec_check":True,
                "note":"Encoded audio payload hashes and durations checked; not proof of perceptual sync. Probe/hash time excluded. No peak RAM measurement."}
        temp_report=pathlib.Path(td)/"receipt.json"
        temp_report.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        # Publish only verified files; same filesystem hard links prevent overwrites.
        os.link(temp,output)
        try:os.link(temp_report,report_path)
        except Exception:
            output.unlink()
            raise
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=pathlib.Path);p.add_argument("output",type=pathlib.Path)
    p.add_argument("--width",type=int,default=1920);p.add_argument("--height",type=int,default=1080)
    p.add_argument("--sharp",type=float,default=.25);p.add_argument("--threads",type=int,default=2)
    p.add_argument("--audio-source",type=pathlib.Path)
    a=p.parse_args()
    try:r=deliver(a.source,a.output,a.width,a.height,a.sharp,a.threads,a.audio_source)
    except (ValueError,RuntimeError,OSError,subprocess.CalledProcessError) as e:p.exit(2,str(e)+"\n")
    print(json.dumps(r,indent=2));return 0
if __name__=="__main__":raise SystemExit(main())
