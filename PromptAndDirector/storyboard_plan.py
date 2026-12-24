"""Deterministic single-sheet H3 planning; no image decoding or GPU work."""
from dataclasses import dataclass

if __package__:
    from ..ReferenceLibrary.reference_manifest import ReferenceSet, Reference, digest
else:
    from ReferenceLibrary.reference_manifest import ReferenceSet, Reference, digest

MAX_PANELS = 9
IMAGE_ROLES = frozenset(("face","body","hair","outfit","room","style","object"))
FPS = 24


@dataclass(frozen=True, slots=True)
class Panel:
    label: str
    rect: tuple[int,int,int,int]
    start_frame: int
    action: str

    def __post_init__(self):
        if not isinstance(self.label,str) or not 1 <= len(self.label) <= 64:
            raise ValueError("Panel label required")
        if (type(self.rect) is not tuple or len(self.rect)!=4
                or any(type(n) is not int for n in self.rect)):
            raise ValueError("Panel rectangle must contain four integers")
        x,y,w,h = self.rect
        if x<0 or y<0 or w<1 or h<1:
            raise ValueError("Invalid panel rectangle")
        if type(self.start_frame) is not int or self.start_frame<0:
            raise ValueError("Invalid panel start")
        if not isinstance(self.action,str) or not self.action.strip() or len(self.action)>2048:
            raise ValueError("Panel action required")


def _timestamp(frame):
    ms = round(frame * 1000 / FPS)
    minutes, rem = divmod(ms,60000)
    seconds, fraction = divmod(rem,1000)
    return f"{minutes:02d}:{seconds:02d}.{fraction:03d}"


@dataclass(frozen=True, slots=True)
class Storyboard:
    sheet: Reference
    sheet_size: tuple[int,int]
    panels: tuple[Panel,...]
    references: ReferenceSet
    frames: int

    def __post_init__(self):
        if not isinstance(self.sheet,Reference) or self.sheet.role!="storyboard":
            raise ValueError("An explicit storyboard reference is required")
        if (type(self.sheet_size) is not tuple or len(self.sheet_size)!=2
                or any(type(n) is not int or not 1<=n<=8192 for n in self.sheet_size)):
            raise ValueError("Invalid sheet size")
        if self.sheet_size[0]*self.sheet_size[1]>16_777_216:
            raise ValueError("Sheet exceeds pixel budget")
        if (type(self.frames) is not int or not 22<=self.frames<=345
                or (self.frames-5)%17):
            raise ValueError("Use supported H3 duration: 17k+5 frames")
        if not isinstance(self.references,ReferenceSet):
            raise ValueError("Reference set required")
        if any(r.role not in IMAGE_ROLES for r in self.references.entries):
            raise ValueError("Single-sheet planner accepts still image roles only")
        if len(self.references.entries)>8:
            raise ValueError("Sheet plus references exceeds nine image inputs")
        if any(r.sha256==self.sheet.sha256 for r in self.references.entries):
            raise ValueError("Storyboard already present in reference inputs")
        if (type(self.panels) is not tuple or not 1<=len(self.panels)<=MAX_PANELS
                or any(not isinstance(p,Panel) for p in self.panels)):
            raise ValueError("Invalid panel count")
        starts = [p.start_frame for p in self.panels]
        if starts[0]!=0 or any(a>=b for a,b in zip(starts,starts[1:])) or starts[-1]>=self.frames:
            raise ValueError("Panel starts must increase within clip")
        if len({p.label for p in self.panels})!=len(self.panels):
            raise ValueError("Duplicate panel label")
        sw,sh=self.sheet_size
        for i,p in enumerate(self.panels):
            x,y,w,h=p.rect
            if x+w>sw or y+h>sh:
                raise ValueError("Panel outside storyboard")
            for q in self.panels[:i]:
                a,b,c,d=q.rect
                if x<a+c and a<x+w and y<b+d and b<y+h:
                    raise ValueError("Storyboard panels overlap")

    def inputs(self):
        """Native port mapping in exact prompt label order; no file copies."""
        return tuple((f"ref_image_{i}",r) for i,r in enumerate(
            (self.sheet,)+self.references.entries))

    def panel_key(self,index):
        if type(index) is not int or not 0<=index<len(self.panels):
            raise ValueError("Invalid panel index")
        return digest({"sheet":self.sheet.sha256,"geometry":self.panels[index].rect,
                       "size":self.sheet_size,"crop":"pixel-rect-v1"})

    def compile(self, summary, sound="N/A", music="N/A"):
        """Draft R2V prompt; human review remains required before generation."""
        if any(not isinstance(v,str) or not v.strip() or len(v)>2048
               for v in (summary,sound,music)):
            raise ValueError("Invalid prompt fields")
        shots = ", ".join(f"[Shot {i+1}]" for i in range(len(self.panels)))
        defs = ["<Picture 1>: storyboard sheet, panels " +
                ", ".join(p.label for p in self.panels) + "."]
        retention = [f"<Picture 1> ({shots}): reference - use the panels as shot composition guides."]
        groups = {}
        for i,r in enumerate(self.references.entries,2):
            if r.role in ("face","body","hair","outfit"):
                groups.setdefault(r.subject,[]).append((i,r.role))
            else:
                defs.append(f"<Picture {i}>: {r.role} reference for {r.subject}.")
                retention.append(f"<Picture {i}> ({shots}): reference - retain relevant {r.role} features.")
        subjects = []
        for i,(name,items) in enumerate(groups.items(),1):
            sources = ", ".join(f"{role} from <Picture {n}>" for n,role in items)
            tag = f"<Subject {i}>"
            subjects.append(f"{tag} ({name})")
            defs.append(f"{tag}: {name}; {sources}.")
            retention.append(f"{tag} ({shots}): partially_preserved - retain the assigned appearance features.")
        detail=[]
        for i,p in enumerate(self.panels,1):
            when = "" if i==1 else f"At {_timestamp(p.start_frame)}, the camera cuts to "
            detail.append(f"[Shot {i}] {when}panel {p.label} of <Picture 1>. {p.action}")
        return ("subject_definitions:\n"+"\n".join(defs)+"\n\nsummary:\n"+summary+
                (" Subjects: "+", ".join(subjects)+"." if subjects else "")+
                "\n\nretention_analysis:\n"+"\n".join(retention)+
                "\n\ndetailed_description:\n"+"\n".join(detail)+
                "\n\noverall_soundscape: "+sound+"\nnon_diegetic_music: "+music)
