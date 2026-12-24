"""Read-only bridge from existing local source packs to native ComfyUI inputs."""
from dataclasses import dataclass
from pathlib import Path
import json
import re
import hashlib
import math

if __package__:
    from .reference_manifest import file_digest
else:
    from ReferenceLibrary.reference_manifest import file_digest

CATEGORY = "Porosh/00 Prepare"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
TEXT_EXT = {".md", ".txt"}
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
MAX_VIDEO_BYTES = 256 * 1024**2
MAX_AUDIO_RATE = 96000
ROLES = ("face", "body", "room", "storyboard", "voice", "outfit", "hair", "motion", "style", "object")
MAX_ENTRIES = 4096
MAX_ASSETS = 512
MAX_PIXELS = 16_777_216
MAX_DOC = 64 * 1024
MAX_CONTEXT = 64 * 1024
MAX_AUDIO_BYTES = 64 * 1024**2
MAX_AUDIO_SECONDS = 120

def configured_roots():
    import folder_paths
    roots = [Path(folder_paths.get_input_directory()).resolve(strict=True)]
    config = Path(folder_paths.get_user_directory()) / "porosh_refpack_roots.json"
    if config.exists():
        with config.open("rb") as f:
            raw = f.read(65537)
        if len(raw) > 65536:
            raise ValueError("RefPack root configuration too large")
        obj = json.loads(raw)
        if not isinstance(obj,list) or len(obj)>16 or any(not isinstance(x,str) for x in obj):
            raise ValueError("RefPack roots must be a JSON list of server-approved folders")
        for x in obj:
            p = Path(x)
            if not p.is_absolute():
                raise ValueError("Configured roots must be absolute")
            p = p.resolve(strict=True)
            if not p.is_dir():
                raise ValueError("Configured root must be a directory")
            if p not in roots:
                roots.append(p)
    return tuple(roots)

def resolve_allowed(value, base, roots, *, directory=False):
    if not isinstance(value,str) or not value.strip() or len(value)>2048:
        raise ValueError("Specify a reference path")
    p = Path(value)
    if ".." in p.parts or (p.drive and not p.is_absolute()):
        raise ValueError("Parent traversal or drive-relative path is not allowed")
    p = (p if p.is_absolute() else base/p).resolve(strict=True)
    if not any(p.is_relative_to(r) for r in roots):
        raise ValueError("Reference is outside the server-approved roots")
    if (not p.is_dir() if directory else not p.is_file()):
        raise ValueError("Wrong reference path type")
    return p

def checked_relative(value, base, roots):
    p=Path(value)
    if p.is_absolute() or p.drive or ".." in p.parts:
        raise ValueError("Manifest references must be relative")
    return resolve_allowed(value,base,roots)

def classify(p):
    parts = [re.sub(r"[^a-z0-9]", "", x.lower()) for x in p.parts]
    name = parts[-1]
    if p.suffix.lower() in AUDIO_EXT:
        return "voice"
    if p.suffix.lower() in VIDEO_EXT:
        return "motion"
    if p.suffix.lower() not in IMAGE_EXT:
        return None
    if any("faceauthority" in x or "faceidentity" in x for x in parts) or "faceapproved" in name:
        return "face"
    if any("bodyauthority" in x or "bodyturn" in x for x in parts):
        return "body"
    for role, words in [("storyboard",("storyboard",)),("room",("room","environment","background")),("outfit",("wardrobe","outfit")),("hair",("hairstyle","hair")),("face",("face","identity","headshot")),("body",("fullbody","body","turnaround")),("style",("style",))]:
        if any(any(word in x for word in words) for x in parts):
            return role
    return None

def bounded_files(folder, roots):
    # Metadata enumeration only. No recursive traversal of links or unbounded scans.
    todo=[(folder,0)]
    out=[]
    seen=0
    while todo:
        base,depth=todo.pop()
        for p in sorted(base.iterdir(),key=lambda p:(p.name.casefold(),p.name)):
            seen+=1
            if seen>MAX_ENTRIES:
                raise ValueError("Reference folder exceeds entry budget")
            if p.is_symlink() or getattr(p.lstat(),"st_file_attributes",0)&1024:
                continue
            if p.is_dir():
                if depth<7:
                    todo.append((p,depth+1))
                continue
            if p.is_file() and p.suffix.lower() in IMAGE_EXT|AUDIO_EXT|TEXT_EXT|VIDEO_EXT:
                out.append(resolve_allowed(str(p),folder,roots))
                if len(out)>MAX_ASSETS:
                    raise ValueError("Reference folder exceeds asset budget")
    return sorted(out,key=lambda p:str(p).casefold())

def text_document(path):
    if path.suffix.lower() not in TEXT_EXT:
        raise ValueError("Use UTF-8 Markdown or text documents")
    with path.open("rb") as f:
        raw=f.read(MAX_DOC+1)
    if len(raw)>MAX_DOC:
        raise ValueError("Document exceeds 64 KiB")
    return raw.decode("utf-8-sig")

def pick(candidates, role):
    if not candidates:
        return None
    if len(candidates)==1:
        return candidates[0]
    # Only explicit authority wins. Never average weaker images into identity.
    if role in ("face","body"):
        preferred=[p for p in candidates if (("authority" in p.stem.lower() and role=="face") or ("approved" in p.stem.lower() and role=="body"))]
        if len(preferred)==1:
            return preferred[0]
    return None

@dataclass(frozen=True)
class Package:
    name: str
    roots: tuple
    sources: tuple
    hashes: tuple
    context: str
    fingerprint: str
    missing: tuple
    candidates: tuple = ()

    def get(self,role):
        path=dict(self.sources).get(role)
        if path is None:
            raise ValueError(f"No unambiguous {role} reference; select an explicit file")
        # Detect changes between package resolution and native decoding.
        p=resolve_allowed(str(path),self.roots[0],self.roots)
        if file_digest(p)!=dict(self.hashes)[role]:
            raise ValueError("Reference changed; rerun package preparation")
        return p

def prepare_package(location, roots, overrides=None, documents="", shot=""):
    roots=tuple(Path(r).resolve(strict=True) for r in roots)
    if not roots:
        raise ValueError("No approved reference roots")
    if not isinstance(location,str) or not location.strip():
        raise ValueError("Select a local folder or pack.json")
    # Relative paths resolve under the Comfy input root, absolute paths under approved roots.
    given=Path(location)
    base=roots[0]
    if not given.is_absolute():
        given=base/given
    resolved=given.resolve(strict=True)
    if not any(resolved.is_relative_to(r) for r in roots):
        raise ValueError("Package is outside approved roots")
    manifest=(resolved/"pack.json") if resolved.is_dir() else resolved
    candidates={r:[] for r in ROLES}
    expected={}
    chosen={}
    docs=[]
    name=resolved.name
    if manifest.is_file():
        manifest=resolve_allowed(str(manifest),base,roots)
        with manifest.open("rb") as f:
            raw=f.read(8*1024**2+1)
        if len(raw)>8*1024**2:
            raise ValueError("Pack manifest exceeds budget")
        obj=json.loads(raw)
        if not isinstance(obj,dict) or obj.get("version")!=1 or not isinstance(obj.get("files"),list) or not 1<=len(obj["files"])<=MAX_ASSETS:
            raise ValueError("Expected existing RefMod library pack.json v1")
        name=str(obj.get("name") or resolved.name)[:128]
        parent=manifest.parent
        # Existing Rust library manifests are relative to library root, not pack folder.
        if parent.parent.name=="packs":
            parent=parent.parent.parent
        for item in obj["files"]:
            if not isinstance(item,dict) or not isinstance(item.get("path"),str):
                raise ValueError("Invalid manifest entry")
            p=checked_relative(item["path"],parent,roots)
            expected[p]=item.get("sha256")
            if not re.fullmatch("[0-9a-f]{64}",str(expected[p])):
                raise ValueError("Invalid manifest digest")
            role={"identity":"face","body":"body","wardrobe":"outfit"}.get(item.get("role"))
            kind=item.get("kind")
            if kind=="audio":
                role="voice"
            elif kind=="image":
                role=role or classify(p.relative_to(parent))
            elif kind=="video" and item.get("role") in ("motion","voice"):
                role=item["role"]
            else:
                role=None
            if role in candidates:
                candidates[role].append(p)
            if kind=="metadata" and p.suffix.lower() in TEXT_EXT:
                docs.append(p)
        for field,role in (("identity","face"),("body","body")):
            if obj.get(field):
                p=checked_relative(obj[field],parent,roots)
                if p not in expected or p.suffix.lower() not in IMAGE_EXT:
                    raise ValueError("Pack authority is not a listed still image")
                chosen[role]=p
        doc_base=parent
    elif resolved.is_dir():
        doc_base=resolved
        files=bounded_files(resolved,roots)
        for p in files:
            role=classify(p.relative_to(resolved))
            if role:
                candidates[role].append(p)
            stem=re.sub("[^a-z]","",p.stem.lower())
            if p.suffix.lower() in TEXT_EXT and any(t in stem for t in ("readme","biography","bio","anatomy","wardrobe","preferences","personality","roomdescription","characterdescription")):
                docs.append(p)
    else:
        raise ValueError("Select a folder or existing pack.json")
    for role in ROLES:
        if role not in chosen:
            p=pick(candidates[role],role)
            if p is not None:
                chosen[role]=p
    for role,value in (overrides or {}).items():
        if role not in ROLES:
            raise ValueError("Unknown reference role")
        if value and value.strip():
            chosen[role]=resolve_allowed(value,doc_base,roots)
    for role,p in chosen.items():
        ext=(AUDIO_EXT|VIDEO_EXT if role=="voice" else VIDEO_EXT|IMAGE_EXT if role=="motion" else IMAGE_EXT)
        if p.suffix.lower() not in ext:
            raise ValueError(f"{role}: unsupported file type")
    if documents.strip():
        docs=[resolve_allowed(line.strip(),doc_base,roots) for line in documents.splitlines() if line.strip()]
    docs=sorted(set(docs),key=lambda p:str(p).casefold())
    if len(docs)>16:
        raise ValueError("Choose at most 16 context documents")
    context=[]
    for p in docs:
        txt=text_document(p)
        if p in expected and file_digest(p)!=expected[p]:
            raise ValueError("Pack document changed; refresh manifest")
        context.append(f"[{p.stem}]\n{txt.strip()}")
    if shot.strip():
        context.append("[Shot]\n"+shot.strip())
    context="\n\n".join(context)
    if len(context.encode("utf-8"))>MAX_CONTEXT:
        raise ValueError("Combined context exceeds 64 KiB; select relevant documents")
    hashes=[]
    for role,p in sorted(chosen.items()):
        h=file_digest(p)
        if p in expected and h!=expected[p]:
            raise ValueError(f"{role}: manifest checksum mismatch; refresh source pack")
        hashes.append((role,h))
    stamp=hashlib.sha256(json.dumps([name,[(r,str(p)) for r,p in sorted(chosen.items())],hashes,context],ensure_ascii=True,separators=(",",":")).encode()).hexdigest()
    return Package(name,roots,tuple(sorted(chosen.items())),tuple(hashes),context,stamp,tuple(r for r in ("face","body","room","storyboard","voice") if r not in chosen),tuple((r,tuple(str(p) for p in paths)) for r,paths in candidates.items() if paths))

def image_tensor(path,max_pixels):
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        if im.width*im.height>MAX_PIXELS or getattr(im,"n_frames",1)!=1:
            raise ValueError("Use a still reference of at most 16 MP")
        rgb=ImageOps.exif_transpose(im).convert("RGB")
        if rgb.width*rgb.height>max_pixels:
            scale=(max_pixels/(rgb.width*rgb.height))**.5
            rgb=rgb.resize((max(1,int(rgb.width*scale)),max(1,int(rgb.height*scale))),Image.Resampling.LANCZOS)
        a=np.array(rgb,dtype=np.float32)
        a*=1./255.
    return torch.from_numpy(a)[None]

class PoroshReferencePackage:
    CATEGORY=CATEGORY
    DESCRIPTION="Use one approved local reference folder or existing pack.json; select exact authorities and optional documents. No uploads or copied assets."
    RETURN_TYPES=("POROSH_REFPACK","STRING","STRING")
    RETURN_NAMES=("package","context","report")
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"folder_or_pack":("STRING",{"default":"references"}),"shot":("STRING",{"default":"","multiline":True}),"documents":("STRING",{"default":"","multiline":True}),"face":("STRING",{"default":""}),"body":("STRING",{"default":""}),"room":("STRING",{"default":""}),"storyboard":("STRING",{"default":""}),"voice":("STRING",{"default":""})},"optional":{r:("STRING",{"default":""}) for r in ("outfit","hair","motion","style","object")}}
    @classmethod
    def _prepare(cls,folder_or_pack,shot="",documents="",**overrides):
        return prepare_package(folder_or_pack,configured_roots(),overrides,documents,shot)
    @classmethod
    def IS_CHANGED(cls,**kwargs):
        return cls._prepare(**kwargs).fingerprint
    def run(self,**kwargs):
        pack=self._prepare(**kwargs)
        report=json.dumps({"name":pack.name,"selected_roles":[r for r,_ in pack.sources],"missing_or_ambiguous":pack.missing,"candidate_counts":{r:len(paths) for r,paths in pack.candidates},"fingerprint":pack.fingerprint},indent=2)
        return pack,pack.context,report

class PoroshReferenceImage:
    CATEGORY=CATEGORY
    DESCRIPTION="Select a reference role from the package. Independent image output; aspect ratio preserved, no repeated upload."
    RETURN_TYPES=("IMAGE",)
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"package":("POROSH_REFPACK",),"role":(tuple(r for r in ROLES if r!="voice"),),"max_pixels":("INT",{"default":1048576,"min":4096,"max":MAX_PIXELS})}}
    def run(self,package,role,max_pixels):
        p=package.get(role)
        if p.suffix.lower() not in IMAGE_EXT:
            raise ValueError("Select a still image; use Package Motion for video")
        return (image_tensor(p,max_pixels),)

def load_reference_voice(path):
    """Decode only the selected audio stream into one bounded CPU buffer."""
    import av
    import torch
    limit=MAX_VIDEO_BYTES if path.suffix.lower() in VIDEO_EXT else MAX_AUDIO_BYTES
    if path.stat().st_size>limit:
        raise ValueError("Reference media exceeds byte budget")
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError("Selected reference has no audio stream")
        stream=container.streams.audio[0]
        if len(container.streams.audio)!=1:
            raise ValueError("Select a reference with one audio stream")
        rate=stream.codec_context.sample_rate
        channels=stream.channels
        duration=float(stream.duration*stream.time_base) if stream.duration is not None and stream.time_base else (container.duration or 0)/1_000_000
        if not 0<duration<=MAX_AUDIO_SECONDS or not 0<rate<=MAX_AUDIO_RATE or channels not in (1,2):
            raise ValueError("Use a known-duration mono/stereo recording of at most 120 seconds and 96 kHz")
        capacity=min(MAX_AUDIO_SECONDS*rate,math.ceil((duration+0.5)*rate))
        waveform=torch.empty((channels,capacity),dtype=torch.float32,device="cpu")
        resampler=av.AudioResampler(format="fltp",layout="mono" if channels==1 else "stereo",rate=rate)
        used=0
        def append(frames):
            nonlocal used
            for frame in frames:
                buf=torch.from_numpy(frame.to_ndarray())
                n=buf.shape[-1]
                if used+n>capacity or buf.shape[0]!=channels or not torch.isfinite(buf).all():
                    raise ValueError("Decoded audio exceeds budget or contains invalid samples")
                waveform[:,used:used+n].copy_(buf)
                used+=n
        for frame in container.decode(stream):
            append(resampler.resample(frame))
        append(resampler.resample(None))
        if not used:
            raise ValueError("No audio samples decoded")
    return {"waveform":waveform[:,:used].unsqueeze(0),"sample_rate":rate}

class PoroshReferenceVoice:
    CATEGORY=CATEGORY
    DESCRIPTION="Load an explicitly selected standalone recording or the audio stream of a reference video. Does not synthesize speech."
    RETURN_TYPES=("AUDIO",)
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"package":("POROSH_REFPACK",)}}
    def run(self,package):
        return (load_reference_voice(package.get("voice")),)

class PoroshReferenceMotion:
    CATEGORY=CATEGORY
    DESCRIPTION="Return a selected motion video as a native VIDEO handle; no frame batch or model loaded."
    RETURN_TYPES=("VIDEO",)
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"package":("POROSH_REFPACK",)}}
    def run(self,package):
        p=package.get("motion")
        if p.suffix.lower() not in VIDEO_EXT or p.stat().st_size>MAX_VIDEO_BYTES:
            raise ValueError("Select a motion video of at most 256 MiB")
        from comfy_api.latest import InputImpl
        return (InputImpl.VideoFromFile(str(p)),)

def reference_prompt(package, stage, profile, instruction, include_context=True):
    """Bind ordered raw reference roles; model-specific rewriting remains native."""
    if stage=="storyboard image":
        roles=("face","body","room")
    elif stage=="video from storyboard":
        roles=("storyboard","face","body","room")
    else:
        raise ValueError("Unknown production stage")
    sources=dict(package.sources)
    missing=[r for r in roles if r not in sources]
    if missing:
        raise ValueError("Missing required references: "+", ".join(missing))
    if not isinstance(instruction,str) or not instruction.strip() or len(instruction.encode("utf-8"))>8192:
        raise ValueError("Provide a concise shot instruction (maximum 8 KiB)")
    labels={
        "MiniMax H3 / P-H3":lambda i:f"<Picture {i+1}>",
        "Qwen Image":lambda i:f"<image{i+1}>",
        "FLUX 3":lambda i:f"<ref_image_{i}>",
        "numbered images":lambda i:f"image {i+1}",
    }
    if profile not in labels:
        raise ValueError("Unknown reference label profile")
    meaning={"face":"facial identity", "body":"physique and proportions", "room":"setting and environment", "storyboard":"shot composition and action guide"}
    order=[(labels[profile](i),r) for i,r in enumerate(roles)]
    lines=[f"Use {tag} for {meaning[role]}." for tag,role in order]
    if include_context and package.context.strip():
        if len(package.context.encode("utf-8"))>16384:
            raise ValueError("Select shorter relevant documents for this prompt (16 KiB limit); full package context remains available")
        lines.extend(("", "Character and scene reference notes:",package.context))
    lines.extend(("",instruction.strip()))
    return "\n".join(lines),json.dumps([{"input_index":i+1,"label":tag,"role":role} for i,(tag,role) in enumerate(order)],indent=2)

class PoroshReferencePrompt:
    CATEGORY=CATEGORY
    DESCRIPTION="Prepare ordered role labels and selected character notes. Output is a draft for the model's native prompt or storyboard rewriter; no inference."
    RETURN_TYPES=("STRING","STRING")
    RETURN_NAMES=("draft_prompt","reference_order")
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"package":("POROSH_REFPACK",),"stage":(["storyboard image","video from storyboard"],),"profile":(["MiniMax H3 / P-H3","Qwen Image","FLUX 3","numbered images"],),"instruction":("STRING",{"default":"","multiline":True}),"include_context":("BOOLEAN",{"default":True})}}
    def run(self,package,stage,profile,instruction,include_context):
        return reference_prompt(package,stage,profile,instruction,include_context)

NODE_CLASS_MAPPINGS={c.__name__:c for c in (PoroshReferencePackage,PoroshReferenceImage,PoroshReferenceVoice,PoroshReferencePrompt,PoroshReferenceMotion)}
NODE_DISPLAY_NAME_MAPPINGS={"PoroshReferencePackage":"KS Reference Package","PoroshReferenceImage":"KS Package Image","PoroshReferenceVoice":"KS Package Voice","PoroshReferencePrompt":"KS Package Prompt","PoroshReferenceMotion":"KS Package Motion"}
