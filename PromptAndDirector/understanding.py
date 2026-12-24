"""Bounded media evidence and optional endpoint-assisted prompt preparation."""
import base64
import re
import io
import ipaddress
import json
import math
import os
import urllib.parse
import urllib.request
import urllib.error
import numpy as np
import cv2
from PIL import Image
from .preparation import prompt_text
from .camera_evidence import pair_motion, summarize_motion, shot_samples
from .prompt_review import shot_records, shot_proposals, review_proposals, render_shots, render_review

def sample_indices(count,limit):
    if count<1 or limit<1:raise ValueError("Empty media or invalid sample limit")
    n=min(count,limit)
    return [0] if n==1 else [i*(count-1)//(n-1) for i in range(n)]

def thumbnail(frame,edge):
    if hasattr(frame,"detach"):
        # Convert one frame only; do not move the entire video to host.
        frame=frame.detach().to(device="cpu",dtype=__import__("torch").float32).numpy()
    a=np.asarray(frame)
    if a.ndim!=3 or a.shape[-1]!=3 or min(a.shape[:2])<1 or not np.isfinite(a).all():raise ValueError("Expected finite RGB frame")
    h,w=a.shape[:2]
    if max(h,w)>edge:
        s=edge/max(h,w);a=cv2.resize(a,(max(1,round(w*s)),max(1,round(h*s))),interpolation=cv2.INTER_AREA)
    return np.rint(np.clip(a,0,1)*255).astype(np.uint8)

def evidence(images,fps,scan_cap=240):
    if images is None:return {"media":"none","shots":[],"limitations":"No media supplied."}
    n,h,w,c=images.shape
    if c!=3 or not n or not math.isfinite(fps) or fps<=0:raise ValueError("Invalid RGB media or FPS")
    picks=sample_indices(n,scan_cap)
    prev=prevhist=None
    anchor=None; anchor_idx=0; pairs=[]
    motion_stride=max(1,math.ceil(fps*.20))
    diffs=[];dist=[];luma=[];sharp=[];rgb=np.zeros(3,np.float64)
    for i in picks:
        a=thumbnail(images[i],192)
        gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
        hist=cv2.calcHist([cv2.cvtColor(a,cv2.COLOR_RGB2HSV)],[0,1],None,[24,8],[0,180,0,256])
        hist/=max(1.,float(hist.sum()))
        luma.append(float(gray.mean()/255))
        sharp.append(float(cv2.Laplacian(gray,cv2.CV_32F).var()))
        rgb+=a.mean(axis=(0,1))
        if prev is not None:
            diffs.append(float(cv2.absdiff(gray,prev).mean()/255))
            dist.append(float(cv2.compareHist(hist,prevhist,cv2.HISTCMP_BHATTACHARYYA)))
        prev=gray;prevhist=hist
        if anchor is None:
            anchor=gray;anchor_idx=i
        elif i-anchor_idx>=motion_stride:
            dt=(i-anchor_idx)/fps
            estimate=pair_motion(anchor,gray,dt) if dt<=1. else None
            pairs.append((anchor_idx,i,estimate))
            anchor=gray;anchor_idx=i
    # Conservative hard-cut candidates, not dissolve or camera tracking.
    floor=max(.12,3*float(np.median(diffs))) if diffs else .12
    boundaries=[0]
    for j,(d,s) in enumerate(zip(diffs,dist),1):
        idx=picks[j]
        if d>=floor and s>=.55 and (idx-boundaries[-1])/fps>=.4:
            boundaries.append(idx)
    shots=[{"start_frame":a,"end_frame_exclusive":b,"start_seconds":round(a/fps,3),"end_seconds":round(b/fps,3)}
           for a,b in zip(boundaries,boundaries[1:]+[n])]
    for shot in shots:
        shot["global_motion"]=summarize_motion(shot,pairs)
    activity={picks[j]:round(d,4) for j,d in enumerate(diffs,1) if picks[j] not in boundaries}
    return {"media":"image" if n==1 else "frame_batch","width":w,"height":h,"frames":n,"fps":fps,
            "scanned_frames":len(picks),"mean_rgb":[round(float(v),1) for v in rgb/len(picks)],
            "mean_luma":round(float(np.mean(luma)),4),"preview_laplacian_variance":round(float(np.mean(sharp)),3),
            "mean_sample_difference":round(float(np.mean(diffs)),4) if diffs else 0.,
            "shots":shots,"sample_activity":activity,"motion_pairs":len(pairs),"limitations":"Sampled RGB statistics, possible hard cuts and robust global image-motion estimates. Global translation/scale/rotation may be camera OR scene/subject motion; no camera trajectory, physical depth, semantic recognition, audio or anatomy assessment. Low texture, cuts and fast motion can yield unknown."}

def endpoint_url(value):
    raw=value.strip()
    u=urllib.parse.urlsplit(raw)
    if u.scheme not in ("http","https") or not u.hostname or u.username or u.password or u.query or u.fragment:raise ValueError("Use a clean HTTP(S) endpoint URL")
    host=u.hostname
    if host!="localhost":
        try:ip=ipaddress.ip_address(host)
        except ValueError:raise ValueError("Use localhost or an explicit private LAN IP")
        private=ip.is_loopback or any(ip in net for net in (
            ipaddress.ip_network("10.0.0.0/8"),ipaddress.ip_network("172.16.0.0/12"),
            ipaddress.ip_network("192.168.0.0/16"),ipaddress.ip_network("fc00::/7")))
        if not private:raise ValueError("Public destinations are disabled")
    path=u.path.rstrip("/")
    if path.endswith("/chat/completions"):pass
    elif path.endswith("/v1"):path+="/chat/completions"
    elif not path:path="/v1/chat/completions"
    else:raise ValueError("Paste the base /v1 URL or full /chat/completions URL")
    return urllib.parse.urlunsplit((u.scheme,u.netloc,path,"",""))

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):raise ValueError("Endpoint redirects are blocked")

def request_json(url,payload=None,timeout=60):
    headers={"Accept":"application/json"}
    key=os.environ.get("KS_ASSISTANT_API_KEY","").strip()
    if key:headers["Authorization"]="Bearer "+key
    data=None
    if payload is not None:
        data=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode("utf-8")
        if len(data)>8*1024*1024:raise ValueError("Request exceeds 8 MiB")
        headers["Content-Type"]="application/json"
    req=urllib.request.Request(url,data=data,headers=headers)
    # Do not use ambient HTTP proxies or follow redirects for reference media.
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    with opener.open(req,timeout=timeout) as response:
        raw=response.read(2*1024*1024+1)
    if len(raw)>2*1024*1024:raise ValueError("Response exceeds 2 MiB")
    return json.loads(raw)

def resolve_model(url,model,timeout):
    if model.strip():return model.strip()
    data=request_json(url.removesuffix("/chat/completions")+"/models",timeout=min(timeout,15))
    ids=[x["id"] for x in data.get("data",[]) if isinstance(x,dict) and isinstance(x.get("id"),str)]
    if len(ids)!=1:raise ValueError("Specify model ID when endpoint lists zero or multiple models")
    return ids[0]

def reference_order(text):
    if len(text)>4096:
        raise ValueError("Reference role labels exceed limit")
    entries=json.loads(text)
    if not isinstance(entries,list) or not 1<=len(entries)<=8:
        raise ValueError("Reference order requires 1–8 entries")
    for i,entry in enumerate(entries,1):
        if (not isinstance(entry,dict) or type(entry.get("input_index")) is not int
                or entry["input_index"]!=i or not isinstance(entry.get("role"),str)
                or not isinstance(entry.get("label"),str)
                or not entry["role"].strip() or not entry["label"].strip()
                or len(entry["label"])+len(entry["role"])+2>160):
            raise ValueError("Reference order requires consecutive indices and bounded labels and roles")
    return entries

def reference_roles(text,count):
    if len(text)>4096:
        raise ValueError("Reference role labels exceed limit")
    if text.lstrip().startswith("["):
        roles=[f'{e["label"]}: {e["role"]}' for e in reference_order(text)]
    else:
        roles=[x.strip() for x in text.splitlines() if x.strip()]
    if any(len(x)>160 for x in roles):
        raise ValueError("Reference role labels exceed limit")
    if roles and len(roles)!=count:
        raise ValueError("Provide exactly one role label per reference image")
    return roles or [f"reference {i+1}" for i in range(count)]

def reference_evidence(images,roles):
    return {"media":"reference_images","references":[{"role":role,"index":i,"statistics":evidence(images[i][None],1.)} for i,role in enumerate(roles)],"shots":[],"limitations":"Independent still references, no temporal or identity inference."}

def visual_content(images,fps,limit,edge,facts=None,roles=None):
    if images is None:return [],[]
    n=len(images);parts=[]
    picks=shot_samples(facts["shots"],n,limit,facts.get("sample_activity")) if facts and facts.get("shots") else sample_indices(n,limit)
    for i in picks:
        a=thumbnail(images[i],edge)
        with io.BytesIO() as b:
            Image.fromarray(a).save(b,format="JPEG",quality=82)
            uri="data:image/jpeg;base64,"+base64.b64encode(b.getvalue()).decode("ascii")
        label=f"Reference image {i+1}, user-assigned role: {roles[i]}" if roles is not None else f"Reference frame {i}, batch timestamp {i/fps:.3f}s"
        parts.extend([{"type":"text","text":label},
                      {"type":"image_url","image_url":{"url":uri}}])
    return parts,picks

def h3_format_valid(text):
    """Check section structure only; never treat it as semantic validation."""
    headers=("integrated_multimodal_description","overall_soundscape","non_diegetic_music")
    matches=list(re.finditer(r"(?m)^[ \t]*(integrated_multimodal_description|overall_soundscape|non_diegetic_music):[ \t]*",text))
    if tuple(m.group(1) for m in matches)!=headers or text[:matches[0].start()].strip():
        return False
    return all(text[m.end():matches[i+1].start() if i+1<len(matches) else len(text)].strip() for i,m in enumerate(matches))

def analyze(mode,task,instruction,endpoint,model,fps,max_frames,max_side,timeout,images=None,media_kind="Auto",role_labels=""):
    if mode not in ("Deterministic","Hybrid","AI only"):raise ValueError("Unknown mode")
    if task not in ("Image prompt","Video prompt","Describe media","Review output","Shot prompts","Review corrections"):raise ValueError("Unknown task")
    if not math.isfinite(fps) or fps<=0 or not 1<=max_frames<=8 or not 128<=max_side<=768 or not 5<=timeout<=300:raise ValueError("Invalid analysis budget")
    if len(instruction)>65536:raise ValueError("Instruction exceeds limit")
    if isinstance(images,tuple):
        if media_kind!="Reference images" or not images or any(len(im.shape)!=3 or im.shape[-1]!=3 for im in images):
            raise ValueError("Expected independent RGB reference images")
    elif images is not None and (len(images.shape)!=4 or images.shape[0]<1 or images.shape[-1]!=3):raise ValueError("Expected nonempty BHWC image batch")
    if media_kind not in ("Auto","Video frames","Reference images"):raise ValueError("Unknown media kind")
    roles=None
    if task=="Shot prompts" and (images is None or media_kind=="Reference images" or len(images)<2):
        raise ValueError("Shot prompts require consecutive video frames")
    if media_kind=="Reference images":
        if images is None:raise ValueError("Connect reference images")
        count=len(images)
        if count>8 or (mode!="Deterministic" and count>max_frames):raise ValueError("Reference count exceeds budget; raise max_frames or select fewer references")
        roles=reference_roles(role_labels,count)
    elif role_labels.strip():raise ValueError("Select Reference images to assign roles")
    facts=(reference_evidence(images,roles) if roles is not None else evidence(images,fps)) if mode!="AI only" else None
    fallback=instruction
    if instruction.strip() and task=="Video prompt":
        try:fallback=prompt_text("H3 base video",instruction,"","","","")
        except ValueError:fallback=instruction
    report={"mode":mode,"task":task,"evidence":facts,"sampled_frames":[],"status":"deterministic"}
    if task=="Shot prompts":
        records=shot_records(facts,images,fps,[])
        report["shot_plan"]=records
        fallback=render_shots(records,instruction)
    elif task=="Review corrections":
        report["review"]={"observations":[],"corrections":[],"applied":False}
        report["original_instruction"]=instruction
        fallback="Review only — no semantic corrections available without AI. Inspect the measured evidence."
    if mode=="Deterministic":
        report["note"]="No semantic recognition or AI rewrite; original instruction or deterministic prompt skeleton only."
        return fallback,json.dumps(report,indent=2),report["status"]
    try:
        url=endpoint_url(endpoint);chosen=resolve_model(url,model,timeout)
        parts,picks=visual_content(images,fps,max_frames,max_side,facts,roles)
        if roles is not None:report["reference_roles"]=roles
        if facts and facts.get("shots"):
            report["covered_shots"]=[j+1 for j,s in enumerate(facts["shots"]) if any(s["start_frame"]<=i<s["end_frame_exclusive"] for i in picks)]
        report["sampled_frames"]=picks
        if task=="Shot prompts":
            records=shot_records(facts,images,fps,picks)
            report["shot_plan"]=records
            report["shot_boundary_source"]="deterministic candidates" if facts else "whole clip only; AI-only mode does not detect boundaries"
        rules=("Keep user instructions authoritative. Separate observations from proposals. Do not invent unseen details, dialogue or audio. "
               "Sampled frames are not continuous video. User-assigned reference roles are instructions, not verified identities. Independent reference images are not a timeline. Preserve requested subjects, style, and exact dialogue. Preserve explicitly tagged <d>...</d> utterances verbatim and in order. "
               "For prompt tasks return only the proposed prompt; for description or review return observations and uncertainty. "
               "For H3 base video use integrated_multimodal_description, overall_soundscape and non_diegetic_music; proposed sound must not be presented as observed.")
        user="Task: "+task+"\nInstruction: "+(instruction or "(none)")
        if facts is not None:
            summary={k:v for k,v in facts.items() if k!="sample_activity"}
            user+="\nMeasured evidence (heuristics, not semantic facts): "+json.dumps(summary)
            user+="\nUse shot intervals to organize the proposal. Identify unsampled shots as uncertain; global image motion does not prove camera movement."
        if task=="Video prompt":
            rules+=" For Video prompt, output only these three literal section headers in order: integrated_multimodal_description:, overall_soundscape:, non_diegetic_music:. Put the proposed shot description after the first header. Use N/A for unspecified sound or music. Do not add observations, proposal headings, Markdown, code fences or commentary."
        if task=="Shot prompts":
            rules+=" For this task return ONLY a JSON object with shots array; each item has integer id, observation and prompt strings. Include exactly the sampled shot IDs; no unsampled shots. Observations describe supplied frames; prompts are proposals. Do not invent observed sound."
            user+="\nShot IDs and intervals: "+json.dumps([s for s in records if s["sampled_frames"]])
        elif task=="Review corrections":
            rules+=" For this task return ONLY a JSON object with observations (array of strings) and corrections (array of objects with issue and suggestion strings). No automatic changes. No visual observations if no images were supplied."
        payload={"model":chosen,"messages":[{"role":"system","content":rules},{"role":"user","content":[{"type":"text","text":user}]+parts if parts else user}],"temperature":.2,"max_tokens":1536,"stream":False}
        result=request_json(url,payload,timeout)
        reply=result["choices"][0]["message"].get("content")
        if not isinstance(reply,str) or not reply.strip():raise ValueError("Endpoint returned no usable text")
        if task=="Shot prompts":
            report["shot_plan"]=shot_proposals(reply,records)
            reply=render_shots(report["shot_plan"],instruction)
        elif task=="Review corrections":
            report["review"]=review_proposals(reply,images is not None)
            reply=render_review(report["review"])
        report.update(status="AI completed; review required",model=chosen)
        if task=="Video prompt":
            # Explicit H3 dialogue tags are user-owned text, not rewrite suggestions.
            dialogue=re.findall(r"<d>(.*?)</d>",instruction,re.DOTALL)
            if dialogue:
                report["dialogue_tags_match"]=dialogue==re.findall(r"<d>(.*?)</d>",reply,re.DOTALL)
                if not report["dialogue_tags_match"]:
                    report["status"]="AI completed; dialogue changed; review required"
            report["h3_format_valid"]=h3_format_valid(reply)
            if not report["h3_format_valid"]:
                report["status"]="AI completed; H3 format invalid; review required"
                report["format_note"]="Expected three nonempty H3 sections in order. Raw proposal retained; review before generation."
        return reply.strip(),json.dumps(report,indent=2),report["status"]
    except (ValueError,KeyError,IndexError,TypeError,OSError,urllib.error.URLError) as exc:
        report.update(status="AI failed; deterministic fallback" if mode=="Hybrid" else "AI failed; no AI output",error=type(exc).__name__)
        return (fallback if mode=="Hybrid" else ""),json.dumps(report,indent=2),report["status"]

class KSPromptUnderstanding:
    CATEGORY="KS/00 Prepare"
    RETURN_TYPES=("STRING","STRING","STRING")
    RETURN_NAMES=("result","evidence_json","status")
    FUNCTION="run"
    DESCRIPTION="Prepare prompts and inspect reference media. Deterministic mode makes no API call. Hybrid combines bounded CPU evidence and an optional endpoint. AI-only sends selected frames without a statistical scan."
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"mode":(["Deterministic","Hybrid","AI only"],),
            "task":(["Image prompt","Video prompt","Describe media","Review output","Shot prompts","Review corrections"],),
            "instruction":("STRING",{"default":"","multiline":True}),
            "endpoint":("STRING",{"default":"http://127.0.0.1:1234/v1"}),
            "model":("STRING",{"default":""}),
            "fps":("FLOAT",{"default":24.,"min":.1,"max":240.}),
            "max_frames":("INT",{"default":4,"min":1,"max":8}),
            "max_side":("INT",{"default":512,"min":128,"max":768,"step":64}),
            "timeout":("INT",{"default":90,"min":5,"max":300})},
            "optional":{"images":("IMAGE",),
                        "media_kind":(["Auto","Video frames","Reference images"],{"default":"Auto"}),
                        "role_labels":("STRING",{"default":"","multiline":True,"tooltip":"One label per image, or connect Package Prompt reference_order JSON."}),
                        "package":("POROSH_REFPACK",)}}
    def run(self,mode,task,instruction,endpoint,model,fps,max_frames,max_side,timeout,images=None,media_kind="Auto",role_labels="",package=None):
        if package is not None:
            if images is not None or media_kind=="Video frames" or task=="Shot prompts":
                raise ValueError("Connect a package or an image batch, not both; packages are independent stills")
            from ..ReferenceLibrary.reference_package import image_tensor
            entries=reference_order(role_labels)
            roles=[entry["role"] for entry in entries]
            if len(set(roles))!=len(roles) or not 1<=max_frames<=8 or not 128<=max_side<=768 or (mode!="Deterministic" and len(roles)>max_frames):
                raise ValueError("Select distinct package roles within the reference budget")
            images=tuple(image_tensor(package.get(role),max_side**2)[0] for role in roles)
            media_kind="Reference images"
        return analyze(mode,task,instruction,endpoint,model,fps,max_frames,max_side,timeout,images,media_kind,role_labels)

NODE_CLASS_MAPPINGS={"KSPromptUnderstanding":KSPromptUnderstanding}
NODE_DISPLAY_NAME_MAPPINGS={"KSPromptUnderstanding":"KS Prompt & Understanding"}
