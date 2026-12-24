"""Immutable, model-independent reference records and deterministic cache identities."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re

try:
    from porosh_native import reference_digest as _native_digest
except ImportError:  # Older wheels and pure-Python installations remain supported.
    _native_digest = None

SCHEMA = 1
MAX_REFERENCES = 32
MAX_MANIFEST_BYTES = 128 * 1024
MAX_SOURCE_BYTES = 2 * 1024**3
ROLES = frozenset(("face", "body", "hair", "outfit", "room", "voice", "motion",
                   "style", "object", "storyboard"))
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_SHA = re.compile(r"[0-9a-f]{64}")


def _identifier(value):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("Invalid identifier")
    return value


def digest(value):
    """Canonical JSON fingerprint. Reject nonfinite and oversized metadata."""
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                     allow_nan=False).encode("ascii")
    if len(raw) > MAX_MANIFEST_BYTES:
        raise ValueError("Metadata exceeds budget")
    return sha256(raw).hexdigest()


def require_digest(value):
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise ValueError("Expected SHA-256 fingerprint")
    return value


def relative_source(value):
    if (not isinstance(value, str) or not value or len(value) > 512
            or any(ord(c) < 32 for c in value) or "\\" in value or ":" in value):
        raise ValueError("Use a portable input-relative source path")
    p = PurePosixPath(value)
    if p.is_absolute() or not p.parts or any(x in (".", "..") for x in value.split("/")):
        raise ValueError("Invalid source path")
    if p.as_posix() != value:
        raise ValueError("Source path must be canonical")
    return value


def source_path(root, relative):
    root = Path(root).resolve(strict=True)
    path = (root / relative_source(relative)).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Source must be a file inside the configured root")
    return path


def file_digest(path, limit=MAX_SOURCE_BYTES):
    """Bounded streaming hash; does not decode or copy original media."""
    if _native_digest is not None and isinstance(limit, int) and 0 <= limit <= 2**64 - 1:
        return _native_digest(str(Path(path)), limit)
    h = sha256()
    total = 0
    with Path(path).open("rb") as f:
        while chunk := f.read(1024 * 1024):
            total += len(chunk)
            if total > limit:
                raise ValueError("Source exceeds byte budget")
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True, slots=True)
class Reference:
    subject: str
    role: str
    source: str
    sha256: str

    def __post_init__(self):
        _identifier(self.subject)
        if self.role not in ROLES:
            raise ValueError("Unknown reference role")
        relative_source(self.source)
        require_digest(self.sha256)

    @classmethod
    def from_source(cls, root, subject, role, source):
        return cls(subject, role, source, file_digest(source_path(root, source)))

    def verify(self, root):
        if file_digest(source_path(root, self.source)) != self.sha256:
            raise ValueError("Reference changed; refresh its identity")


@dataclass(frozen=True, slots=True)
class ReferenceSet:
    entries: tuple[Reference, ...]

    def __post_init__(self):
        if not isinstance(self.entries, tuple) or not 1 <= len(self.entries) <= MAX_REFERENCES:
            raise ValueError("Invalid reference count")
        seen = set()
        for ref in self.entries:
            if not isinstance(ref, Reference):
                raise ValueError("Expected Reference")
            key = (ref.subject, ref.role, ref.sha256)
            if key in seen:
                raise ValueError("Duplicate reference in subject and role")
            seen.add(key)

    def to_json(self):
        raw = json.dumps({"schema": SCHEMA, "entries": [asdict(r) for r in self.entries]},
                         ensure_ascii=True, separators=(",", ":")).encode("ascii")
        if len(raw) > MAX_MANIFEST_BYTES:
            raise ValueError("Manifest exceeds budget")
        return raw

    @classmethod
    def from_json(cls, raw):
        if not isinstance(raw, bytes) or len(raw) > MAX_MANIFEST_BYTES:
            raise ValueError("Invalid manifest size")
        obj = json.loads(raw)
        if (not isinstance(obj, dict) or set(obj) != {"schema", "entries"}
                or type(obj["schema"]) is not int or obj["schema"] != SCHEMA
                or not isinstance(obj["entries"], list)
                or not 1 <= len(obj["entries"]) <= MAX_REFERENCES):
            raise ValueError("Invalid reference manifest")
        try:
            return cls(tuple(Reference(**entry) for entry in obj["entries"]))
        except (TypeError, KeyError) as exc:
            raise ValueError("Invalid reference entry") from exc


@dataclass(frozen=True, slots=True)
class EncoderIdentity:
    family: str
    weights: str
    configuration: str

    def __post_init__(self):
        _identifier(self.family)
        require_digest(self.weights)
        require_digest(self.configuration)


def vae_key(ref, encoder, preprocessing):
    """Pixel/audio content, not prompt, role or original path, controls VAE reuse."""
    if not isinstance(ref, Reference) or not isinstance(encoder, EncoderIdentity):
        raise ValueError("Invalid VAE cache identity")
    return digest({"schema": SCHEMA, "kind": "vae", "source": ref.sha256,
                   "encoder": asdict(encoder), "preprocessing": preprocessing})


def conditioning_key(refs, encoder, prompt, settings):
    """Joint multimodal encoding is ordered and must not reuse stale prompts."""
    if not isinstance(refs, ReferenceSet) or not isinstance(encoder, EncoderIdentity):
        raise ValueError("Invalid conditioning identity")
    if not isinstance(prompt, str) or len(prompt.encode("utf-8")) > 65536:
        raise ValueError("Prompt exceeds budget")
    return digest({"schema": SCHEMA, "kind": "conditioning",
                   "references": [(r.subject, r.role, r.sha256) for r in refs.entries],
                   "encoder": asdict(encoder), "prompt_sha256": sha256(prompt.encode()).hexdigest(),
                   "settings": settings})
