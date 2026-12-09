"""Metadata-first read-only reference container interoperability.

Foreign files are NOT proof of encoder identity. Loading yields reference
data, not native conditioning; qualification is required before injection.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import math

if __package__:
    from .tensor_validation import validate_cpu_values
    from .reference_manifest import file_digest, require_digest
else:
    from tensor_validation import validate_cpu_values
    from reference_manifest import file_digest, require_digest

MAX_FILE = 2 * 1024**3
MAX_HEADER = 256 * 1024
MAX_MEMBERS = 256
DTYPE_BYTES = {"F16": 2, "BF16": 2, "F32": 4}
H3_TARGETS = ("h3", "h3_image", "h3_video")


@dataclass(frozen=True, slots=True)
class Member:
    index: int
    group: str
    role: str
    kind: str
    fields: tuple
    shapes: tuple
    dtypes: tuple
    byte_count: int
    tokens: int
    timestamps: tuple = ()


def _stamp(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _header(path):
    if not path.is_file() or path.stat().st_size > MAX_FILE:
        raise ValueError("Reference container exceeds file budget")
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8 or not 2 <= int.from_bytes(prefix, "little") <= MAX_HEADER:
            raise ValueError("Reference container header exceeds budget")


def _layout(kind, shape):
    if kind == "audio":
        if len(shape) != 4 or shape[:3] != (1,32,2) or shape[3] < 1:
            raise ValueError("Invalid H3 audio geometry")
        return 2 * shape[3]
    if (kind not in ("image", "video") or len(shape) != 5 or shape[:2] != (1,24)
            or any(n < 1 for n in shape[2:]) or any(n % 2 for n in shape[-2:])
            or kind == "image" and shape[2] != 1):
        raise ValueError("Invalid H3 visual geometry")
    return shape[2] * (shape[3] // 2) * (shape[4] // 2)


def _member(f, index, group, role, kind, fields, timestamps=(), *, nougan=False):
    if not isinstance(group, str) or len(group) > 256 or not isinstance(role, str) or len(role) > 64:
        raise ValueError("Invalid reference labels")
    shapes, dtypes, total = [], [], 0
    for field, key in fields:
        if not isinstance(key, str) or key not in f.keys():
            raise ValueError("Missing reference tensor")
        sl = f.get_slice(key)
        shape = tuple(sl.get_shape())
        dtype = sl.get_dtype()
        if (dtype not in DTYPE_BYTES and not (nougan and field=="vision" and dtype=="U8")) or not 1 <= len(shape) <= 5 or min(shape) < 1:
            raise ValueError("Unsupported reference tensor")
        if nougan and field=="vision" and dtype!="U8":
            raise ValueError("Expected stored uint8 Nougan RGB")
        # Bound the actual returned float32 RGB bytes, not just packed bytes.
        total += math.prod(shape) * (4 if nougan and field=="vision" else DTYPE_BYTES[dtype])
        shapes.append(shape)
        dtypes.append(dtype)
    latent_shape=shapes[0]
    if nougan and len(latent_shape)==4:
        latent_shape=latent_shape[:2]+(1,)+latent_shape[2:]
    tokens = _layout(kind, latent_shape)
    if len(shapes) == 2:
        v = shapes[1]
        if (kind == "audio" or len(v) != 4 or v[-1] != 3
                or kind == "image" and v[0] != 1):
            raise ValueError("Invalid RGB vision geometry")
        if nougan and (v[1] != latent_shape[-2]*16 or v[2] != latent_shape[-1]*16):
            raise ValueError("Nougan image/latent geometry mismatch")
        if kind == "video":
            if (not isinstance(timestamps, (list, tuple)) or len(timestamps) != v[0]
                    or any(type(t) not in (int,float) or not math.isfinite(t) for t in timestamps)
                    or any(a > b for a,b in zip(timestamps, timestamps[1:]))):
                raise ValueError("Invalid video timestamps")
    return Member(index, group, role, kind, tuple(fields), tuple(shapes),
                  tuple(dtypes), total, tokens, tuple(timestamps))


def _records(f):
    meta = f.metadata() or {}
    recognized = [k for k in ("refmod_meta","bexplains_refpack","bexplains_references","nougan_minimaxh3image") if k in meta]
    if len(recognized) != 1:
        raise ValueError("Unknown or ambiguous reference container")
    key = recognized[0]
    obj = json.loads(meta[key])
    if not isinstance(obj, dict):
        raise ValueError("Invalid reference metadata")
    if key=="nougan_minimaxh3image":
        count=obj.get("count")
        if obj.get("format")!="nougan_minimaxh3image_refmod" or type(obj.get("version")) is not int or obj["version"]!=1 or type(count) is not int or not 1<=count<=9:
            raise ValueError("Unsupported Nougan H3 image format")
        return "nougan-h3-image-v1",tuple(_member(f,i,obj.get("name","reference"),"reference","image",(("latent",f"lat_{i}"),("vision",f"img_{i}")),nougan=True) for i in range(count))
    if key == "refmod_meta":
        version = obj.get("_format_version")
        if type(version) is not int or version not in (2,3,4,5):
            raise ValueError("Unsupported RefMod version")
        if version == 5:
            if obj.get("kind") != "bundle":
                raise ValueError("Invalid RefMod bundle")
            refs = obj.get("members")
            if not isinstance(refs,list) or not 1 <= len(refs) <= MAX_MEMBERS:
                raise ValueError("Invalid RefMod member count")
        else:
            refs = [obj]
        out = []
        for i, ref in enumerate(refs):
            if not isinstance(ref,dict) or ref.get("kind") not in ("image","video","audio"):
                raise ValueError("Invalid RefMod member")
            kind = ref["kind"]
            field = "audio_latent" if kind == "audio" else "latent"
            m = _member(f,i,ref.get("name","reference"),"reference",kind,
                        ((field, f"ref_{i}" if version == 5 else "latent"),))
            z = m.shapes[0]
            geometry = {"latent_t": z[-1]} if kind == "audio" else dict(zip(
                ("latent_t","latent_h","latent_w"),z[2:]))
            if any(k in ref and ref[k] != v for k,v in geometry.items()):
                raise ValueError("RefMod metadata disagrees with tensor geometry")
            if kind == "audio" and ref.get("sample_rate",32000) != 32000:
                raise ValueError("Unsupported H3 audio sample rate")
            out.append(m)
        return f"refmod-v{version}", tuple(out)
    if type(obj.get("version")) is not int or obj["version"] != 1:
        raise ValueError("Unsupported RefPack version")
    if key == "bexplains_refpack":
        if obj.get("format") != "bexplains.refpack":
            raise ValueError("Invalid RefPack format")
        groups = [obj]
    else:
        if obj.get("format") != "bexplains.references":
            raise ValueError("Invalid reference set format")
        stored = obj.get("references")
        groups = stored.get("groups") if isinstance(stored,dict) else None
    if not isinstance(groups,list) or not 1 <= len(groups) <= MAX_MEMBERS:
        raise ValueError("Invalid RefPack groups")
    out = []
    for group in groups:
        if not isinstance(group,dict) or group.get("target",group.get("source_target")) not in H3_TARGETS:
            raise ValueError("Only H3 RefPacks are supported")
        entries = group.get("entries")
        if not isinstance(entries,list) or not entries or len(entries)+len(out)>MAX_MEMBERS:
            raise ValueError("Invalid RefPack entry count")
        for e in entries:
            if not isinstance(e,dict):
                raise ValueError("Invalid RefPack entry")
            kind = e.get("kind")
            fields = (("audio_latent",e.get("audio_latent_key")),) if kind == "audio" else (
                ("latent",e.get("latent_key")),("vision",e.get("vision_key")))
            out.append(_member(f,len(out),group.get("name","reference"),
                               group.get("role","reference"),kind,fields,e.get("timestamps",())))
    return "refpack-v1", tuple(out)


class ReferenceContainer:
    """Browse metadata without loading tensors; load selected members under caps."""

    def __init__(self, path):
        from safetensors import safe_open
        self.path = Path(path).resolve(strict=True)
        _header(self.path)
        self._stamp = _stamp(self.path)
        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            self.format, self.members = _records(f)
        self._unchanged()

    def _unchanged(self):
        if _stamp(self.path) != self._stamp:
            raise ValueError("Reference file changed; reopen")

    def load(self, indexes, *, max_bytes=128*1024**2, max_tokens=65536,
             expected_sha256=None):
        """Return ordered selected metadata/tensors; no redundant clones.

        Digest verification is optional for offline browsing but required by
        callers before trusting a foreign file for native model execution.
        """
        from safetensors import safe_open
        import torch
        self._unchanged()
        if (not isinstance(indexes,(tuple,list)) or not indexes or len(indexes)>MAX_MEMBERS
                or any(type(i) is not int or not 0<=i<len(self.members) for i in indexes)
                or len(set(indexes)) != len(indexes)):
            raise ValueError("Invalid member selection")
        if type(max_bytes) is not int or not 1 <= max_bytes <= MAX_FILE or type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("Invalid reference budgets")
        selected = [self.members[i] for i in indexes]
        if sum(m.byte_count for m in selected)>max_bytes or sum(m.tokens for m in selected)>max_tokens:
            raise ValueError("Selected references exceed byte or token budget")
        if expected_sha256 is not None and file_digest(self.path,MAX_FILE)!=require_digest(expected_sha256):
            raise ValueError("Reference container fingerprint mismatch")
        result = []
        with safe_open(str(self.path), framework="pt",device="cpu") as f:
            for m in selected:
                data = {}
                for name,key in m.fields:
                    t = f.get_tensor(key)
                    validate_cpu_values(t, rgb=name == "vision")
                    if self.format=="nougan-h3-image-v1" and name=="vision":
                        t=t.float().div_(255.0)
                    data[name] = t
                result.append((m,data))
        self._unchanged()
        return result
