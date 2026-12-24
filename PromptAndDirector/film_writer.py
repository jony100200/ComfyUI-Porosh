"""Local text-only writing workflow. No model weights loaded in ComfyUI."""
from __future__ import annotations
import json
import math
import re
import hashlib
from pathlib import Path
from dataclasses import dataclass
from .understanding import endpoint_url, resolve_model, request_json

MAX_TEXT=65536
SYSTEM_FILM="""You are a short-film screenwriter and production planner. Follow the user's creative brief. Return only a JSON object, no markdown. Keys: title, logline, characters (array of names), scenes (array). Each scene: id (integer, consecutive from 1), seconds (integer 1-15), location, action, camera, dialogue (array of objects speaker and line), sound, music, video_prompt (all remaining fields strings). Match requested duration exactly. Maintain character, wardrobe and prop continuity. Use physically plausible action, sufficiently timed dialogue and distinct camera directions. video_prompt must be a self-contained visual generation prompt for that scene. Do not claim any media has been generated."""
@dataclass(frozen=True)
class LocalConnection:
    url:str
    model:str
    timeout:int

def bounded(value,label,empty=False):
    if not isinstance(value,str) or len(value)>MAX_TEXT or (not empty and not value.strip()):
        raise ValueError(f"Invalid {label}")
    return value

def validate_plan(raw,seconds):
    bounded(raw,"film plan")
    raw=raw.strip()
    if raw.startswith("```json") and raw.endswith("```"):
        raw=raw[7:-3].strip()
    plan=json.loads(raw)
    if not isinstance(plan,dict):raise ValueError("Film plan must be an object")
    for key in ("title","logline"):bounded(plan.get(key),key)
    chars=plan.get("characters")
    if not isinstance(chars,list) or not 1<=len(chars)<=32:raise ValueError("Characters must be a nonempty list")
    for c in chars:bounded(c,"character")
    if len(set(chars))!=len(chars):raise ValueError("Duplicate character")
    scenes=plan.get("scenes")
    if not isinstance(scenes,list) or not 1<=len(scenes)<=120:raise ValueError("Invalid scene count")
    total=0
    for i,scene in enumerate(scenes,1):
        if not isinstance(scene,dict) or type(scene.get("id")) is not int or scene["id"]!=i:raise ValueError("Scene IDs must be consecutive")
        n=scene.get("seconds")
        if type(n) is not int or not 1<=n<=15:raise ValueError("Scene duration must be 1-15 seconds")
        total+=n
        for key in ("location","action","camera","sound","music","video_prompt"):bounded(scene.get(key),key)
        lines=scene.get("dialogue")
        if not isinstance(lines,list) or len(lines)>32:raise ValueError("Invalid dialogue list")
        for line in lines:
            if not isinstance(line,dict):raise ValueError("Invalid dialogue")
            bounded(line.get("speaker"),"speaker");bounded(line.get("line"),"line")
            if line["speaker"] not in chars:raise ValueError("Dialogue speaker not in character list")
    if total!=seconds:raise ValueError(f"Scene durations total {total}s; expected {seconds}s")
    return plan

def screenplay(plan):
    parts=[plan["title"],plan["logline"],"Characters: "+", ".join(plan["characters"])]
    elapsed=0
    for scene in plan["scenes"]:
        end=elapsed+scene["seconds"]
        parts.extend([f'SCENE {scene["id"]:02d} | {elapsed:03d}-{end:03d}s | {scene["location"]}',
                      "Action: "+scene["action"],"Camera: "+scene["camera"]])
        parts.extend(f'{line["speaker"]}: {line["line"]}' for line in scene["dialogue"])
        parts.extend(["Sound: "+scene["sound"],"Music: "+scene["music"],"Video prompt: "+scene["video_prompt"]])
        elapsed=end
    return "\n\n".join(parts)+"\n"

class PoroshLocalLLM:
    CATEGORY="Porosh/00 Prepare/Writing"
    RETURN_TYPES=("POROSH_LLM","STRING")
    RETURN_NAMES=("connection","model")
    FUNCTION="connect"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"endpoint":("STRING",{"default":"http://127.0.0.1:1234/v1"}),"model":("STRING",{"default":""}),"timeout":("INT",{"default":120,"min":5,"max":300})}}
    def connect(self,endpoint,model,timeout):
        if not 5<=timeout<=300:raise ValueError("Invalid timeout")
        url=endpoint_url(endpoint)
        chosen=resolve_model(url,model,timeout)
        return LocalConnection(url,chosen,timeout),chosen

class PoroshWriteText:
    CATEGORY="Porosh/00 Prepare/Writing"
    RETURN_TYPES=("STRING","STRING","STRING")
    RETURN_NAMES=("text","scene_plan_json","status")
    FUNCTION="write"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"connection":("POROSH_LLM",),"mode":(["Short film","Free text"],),"brief":("STRING",{"multiline":True,"default":""}),"duration_seconds":("INT",{"default":30,"min":1,"max":600}),"temperature":("FLOAT",{"default":0.4,"min":0.0,"max":1.5,"step":0.05}),"max_tokens":("INT",{"default":4096,"min":128,"max":8192}),"revision":("INT",{"default":0,"min":0,"max":2147483647})},"optional":{"previous_text":("STRING",{"forceInput":True}),"direction":("STRING",{"multiline":True,"default":""})}}
    def write(self,connection,mode,brief,duration_seconds,temperature,max_tokens,revision,previous_text="",direction=""):
        if not isinstance(connection,LocalConnection):raise ValueError("Invalid connection")
        bounded(brief,"brief");bounded(previous_text,"previous text",True);bounded(direction,"direction",True)
        if mode not in ("Short film","Free text") or not 1<=duration_seconds<=600 or not math.isfinite(temperature) or not 0<=temperature<=1.5 or not 128<=max_tokens<=8192:raise ValueError("Invalid writing settings")
        system=SYSTEM_FILM if mode=="Short film" else "Write the requested text. Follow the brief and revision direction. Return the finished text without commentary."
        user=brief
        if mode=="Short film":user+=f"\nExact total runtime: {duration_seconds} seconds."
        if previous_text:user+="\nPrevious draft to revise:\n"+previous_text
        if direction:user+="\nDirection:\n"+direction
        payload={"model":connection.model,"messages":[{"role":"system","content":system},{"role":"user","content":user}],"temperature":temperature,"max_tokens":max_tokens,"stream":False}
        response=request_json(connection.url,payload,connection.timeout)
        choice=response["choices"][0]
        if choice.get("finish_reason") in ("length","content_filter"):raise ValueError("Incomplete model reply; increase token budget or revise")
        raw=bounded(choice["message"].get("content"),"model reply")
        if mode=="Free text":return raw,"",f"Draft from {connection.model}; review required"
        plan=validate_plan(raw,duration_seconds)
        return screenplay(plan),json.dumps(plan,ensure_ascii=False,indent=2),f"Validated structure: {len(plan['scenes'])} scenes / {duration_seconds}s; human review required"

class PoroshScenePrompt:
    CATEGORY="Porosh/00 Prepare/Writing"
    RETURN_TYPES=("STRING","STRING","INT")
    RETURN_NAMES=("video_prompt","dialogue","seconds")
    FUNCTION="select"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"scene_plan_json":("STRING",{"forceInput":True}),"scene_id":("INT",{"default":1,"min":1,"max":120})}}
    def select(self,scene_plan_json,scene_id):
        raw=json.loads(bounded(scene_plan_json,"scene plan"))
        total=sum(s["seconds"] for s in raw["scenes"])
        plan=validate_plan(scene_plan_json,total)
        if not 1<=scene_id<=len(plan["scenes"]):raise ValueError("Scene ID outside plan")
        s=plan["scenes"][scene_id-1]
        dialogue="\n".join(f'{x["speaker"]}: {x["line"]}' for x in s["dialogue"])
        return s["video_prompt"],dialogue,s["seconds"]

def save_text(root,filename,text,extension):
    bounded(text,"text")
    if extension not in ("txt","md","json"):raise ValueError("Invalid extension")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",filename):raise ValueError("Use a simple filename without path or extension")
    if filename.upper() in {"CON","PRN","AUX","NUL",*(f"COM{i}" for i in range(1,10)),*(f"LPT{i}" for i in range(1,10))}:raise ValueError("Reserved filename")
    if extension=="json":json.loads(text)
    root=Path(root).resolve(strict=True)
    out=root/"porosh_text"
    out.mkdir(exist_ok=True)
    if not out.resolve().is_relative_to(root):raise ValueError("Output escaped root")
    data=text.encode("utf-8")
    for n in range(10000):
        target=out/(filename+("" if n==0 else f"_{n:03d}")+"."+extension)
        try:
            with target.open("xb") as f:f.write(data)
            return str(target),hashlib.sha256(data).hexdigest()
        except FileExistsError:continue
    raise ValueError("Too many files with this name")

class PoroshSaveText:
    CATEGORY="Porosh/00 Prepare/Writing"
    RETURN_TYPES=("STRING","STRING")
    RETURN_NAMES=("text","saved_path")
    OUTPUT_NODE=True
    FUNCTION="save"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"text":("STRING",{"forceInput":True}),"filename":("STRING",{"default":"short_film"}),"extension":(["txt","md","json"],),"save_revision":("INT",{"default":0,"min":0,"max":2147483647})}}
    def save(self,text,filename,extension,save_revision):
        import folder_paths
        path,digest=save_text(folder_paths.get_output_directory(),filename,text,extension)
        return {"ui":{"text":[text],"saved_path":[path],"sha256":[digest]},"result":(text,path)}

NODE_CLASS_MAPPINGS={c.__name__:c for c in (PoroshLocalLLM,PoroshWriteText,PoroshScenePrompt,PoroshSaveText)}
NODE_DISPLAY_NAME_MAPPINGS={"PoroshLocalLLM":"Local LLM Connection","PoroshWriteText":"Write Text / Short Film","PoroshScenePrompt":"Scene Prompt","PoroshSaveText":"Save Text"}
