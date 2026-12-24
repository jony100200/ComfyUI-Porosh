"""Explicit file-backed encoder identities. Never infer compatibility from shape."""
from pathlib import Path
from weakref import ref

if __package__:
    from ..ReferenceLibrary.reference_manifest import EncoderIdentity, digest, file_digest
else:
    from ReferenceLibrary.reference_manifest import EncoderIdentity, digest, file_digest

MAX_CHECKPOINT_BYTES = 128 * 1024**3
MAX_COMPONENTS = 16


def _stamp(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def fingerprint_encoder(family, components, configuration, *, component_hashes=None):
    """Hash checkpoint/tokenizer/projector files by declared role.

    Call once during explicit model admission, not for each generation. The
    caller must bind the returned identity to the exact loaded model and retire
    it when model settings or weights change. No model files are loaded here.
    """
    if not isinstance(components, dict) or not 1 <= len(components) <= MAX_COMPONENTS:
        raise ValueError("Invalid component inventory")
    if "weights" not in components:
        raise ValueError("Encoder weights are required")
    if component_hashes is not None and set(component_hashes) != set(components):
        raise ValueError("Pinned encoder component roles do not match")
    records = {}
    if any(not isinstance(role, str) or not role or len(role) > 64 for role in components):
        raise ValueError('Invalid component role')
    for role, raw in sorted(components.items()):
        path = Path(raw).resolve(strict=True)
        if not path.is_file():
            raise ValueError("Encoder component must be a file")
        before = _stamp(path)
        if before[2] > MAX_CHECKPOINT_BYTES:
            raise ValueError("Encoder component exceeds budget")
        value = file_digest(path, MAX_CHECKPOINT_BYTES)
        if component_hashes is not None and value != component_hashes[role]:
            raise ValueError(f"Encoder {role} fingerprint mismatch")
        if before != _stamp(path):
            raise ValueError("Encoder component changed while hashing")
        records[role] = value
    return EncoderIdentity(family, digest(records), digest(configuration))


def _runtime_state(model):
    """Conservative admission guard; dynamic patches/hooks are not cacheable."""
    patcher = getattr(model, "patcher", None)
    if patcher is None:
        raise ValueError("Loaded encoder needs a verifiable patcher")
    # Stock ComfyUI CLIP sets manual_cast_dtype=float32 at construction.
    # Admit only that exact built-in setting, never arbitrary object patches.
    import torch
    objects = getattr(patcher, "object_patches", {})
    if not isinstance(objects, dict) or any(
        name != "manual_cast_dtype" or value is not torch.float32
        for name, value in objects.items()
    ):
        raise ValueError("Unsupported encoder object patch")
    if any(getattr(patcher, name, None) for name in
           ("patches", "forced_hooks", "hook_patches", "weight_wrapper_patches",
            "wrappers", "callbacks", "additional_models", "injections")):
        raise ValueError("Patched or hooked encoders are not admitted")
    tokenizer_options = getattr(model, "tokenizer_options", {})
    runtime_options = digest({"layer": getattr(model, "layer_idx", None),
                              "tokenizer": tokenizer_options,
                              "clip_schedule": getattr(model, "use_clip_schedule", False)})
    return (id(patcher), str(getattr(patcher, "patches_uuid", "")),
            runtime_options, tuple((k, str(v)) for k, v in sorted(objects.items())),
            str(getattr(model, "vae_dtype", "")),
            str(getattr(model, "output_device", "")),
            str(getattr(model, "latent_dim", "")))


class EncoderBinding:
    """A capability for an exact loaded object, issued only at explicit admission.

    The caller supplies the authoritative loader and complete configuration.
    File changes or mutable patch state invalidate the capability.
    """
    def __init__(self, model, identity, stamps, state):
        self._model = ref(model)
        self.identity = identity
        self._stamps = tuple(stamps)
        self._state = state

    def require(self, model):
        if self._model() is not model:
            raise ValueError("Encoder binding belongs to a different loaded object")
        if self._state != _runtime_state(model):
            raise ValueError("Encoder runtime state changed; re-admit")
        for path, stamp in self._stamps:
            if _stamp(path) != stamp:
                raise ValueError("Encoder component changed; re-admit")
        return self.identity


def admit_encoder(family, components, configuration, loader, *, component_hashes=None):
    """Hash before explicit load and confirm files did not change during load.

    loader receives the resolved role->Path mapping. It must load precisely
    those files and settings. No implicit downloads or global registry.
    """
    if not isinstance(components, dict) or not 1 <= len(components) <= MAX_COMPONENTS:
        raise ValueError("Invalid component inventory")
    resolved = {role: Path(path).resolve(strict=True) for role, path in components.items()}
    stamps = [(path, _stamp(path)) for path in resolved.values()]
    identity = fingerprint_encoder(family, resolved, configuration, component_hashes=component_hashes)
    model = loader(resolved)
    if any(_stamp(path) != stamp for path, stamp in stamps):
        raise ValueError("Encoder files changed during loading")
    binding = EncoderBinding(model, identity, stamps, _runtime_state(model))
    return model, binding
