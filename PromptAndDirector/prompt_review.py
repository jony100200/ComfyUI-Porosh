"""Structured shot proposals and explicit, non-destructive prompt review."""
import json

def shot_records(facts,images,fps,picks):
    shots=(facts or {}).get("shots") or []
    if not shots and images is not None and images.shape[0]>1:
        n=int(images.shape[0])
        shots=[{"start_frame":0,"end_frame_exclusive":n,"start_seconds":0.,"end_seconds":round(n/fps,3)}]
    return [{"id":i+1,"start_seconds":s["start_seconds"],"end_seconds":s["end_seconds"],
             "start_frame":s["start_frame"],"end_frame_exclusive":s["end_frame_exclusive"],
             "sampled_frames":[j for j in picks if s["start_frame"]<=j<s["end_frame_exclusive"]],
             "global_motion":s.get("global_motion",{"label":"unknown"})}
            for i,s in enumerate(shots)]

def parse_object(text):
    if not isinstance(text,str) or len(text)>65536:raise ValueError("Invalid structured response size")
    text=text.strip()
    if text.startswith("```json") and text.endswith("```"):
        text=text[7:-3].strip()
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d:raise ValueError("Duplicate JSON key")
            d[k]=v
        return d
    value=json.loads(text,object_pairs_hook=unique)
    if not isinstance(value,dict):raise ValueError("Expected JSON object")
    return value

def bounded_text(value,limit=4000):
    if not isinstance(value,str) or not value.strip() or len(value)>limit:
        raise ValueError("Invalid structured text field")
    return value.strip()

def shot_proposals(text,records):
    data=parse_object(text)
    if set(data)!={"shots"} or not isinstance(data["shots"],list):raise ValueError("Expected shots array")
    expected={s["id"] for s in records if s["sampled_frames"]}
    found={}
    for row in data["shots"]:
        if not isinstance(row,dict) or set(row)!={"id","observation","prompt"}:raise ValueError("Unexpected shot fields")
        i=row["id"]
        if type(i) is not int or i not in expected or i in found:raise ValueError("Unexpected, duplicate or unsampled shot ID")
        found[i]={"observation":bounded_text(row["observation"]),"prompt":bounded_text(row["prompt"])}
    if set(found)!=expected:raise ValueError("Missing sampled shot proposal")
    return [{**s,**found.get(s["id"],{"observation":"Not sampled; no semantic observation.","prompt":None}),
             "status":"proposal; review required" if s["id"] in found else "unsampled"}
            for s in records]

def review_proposals(text,media_present):
    data=parse_object(text)
    if set(data)!={"observations","corrections"} or not all(isinstance(data[k],list) for k in data):
        raise ValueError("Expected observations and corrections arrays")
    if len(data["observations"])>8 or len(data["corrections"])>8:raise ValueError("Too many review entries")
    observations=[bounded_text(x,1000) for x in data["observations"]]
    if not media_present and observations:raise ValueError("No media available for visual observations")
    corrections=[]
    for r in data["corrections"]:
        if not isinstance(r,dict) or set(r)!={"issue","suggestion"}:raise ValueError("Unexpected correction fields")
        corrections.append({k:bounded_text(r[k],1500) for k in ("issue","suggestion")})
    return {"observations":observations,"corrections":corrections,"applied":False}

def render_shots(rows,instruction):
    parts=[]
    if instruction.strip():parts.append("Original instruction (retain): "+instruction)
    for s in rows:
        title=f"[Shot {s['id']}] {s['start_seconds']:.3f}-{s['end_seconds']:.3f}s"
        parts.append(title+"\n"+(s.get("prompt") or "[No semantic prompt; review reference manually.]"))
    return "\n\n".join(parts)

def render_review(review):
    lines=["Review only — original instruction not changed."]
    lines+=["Observation: "+x for x in review["observations"]]
    lines+=["Issue: "+r["issue"]+"\nSuggested correction: "+r["suggestion"] for r in review["corrections"]]
    return "\n\n".join(lines)
