"""Exact CPU conditioning cache for native CLIP calls; unsupported trees bypass."""
from dataclasses import asdict
from hashlib import sha256
import json
import math

if __package__:
    from ..ReferenceLibrary.reference_manifest import EncoderIdentity, digest
    from ..ReferenceLibrary.reference_tensor_cache import CacheUnavailable
else:
    from ReferenceLibrary.reference_manifest import EncoderIdentity, digest
    from ReferenceLibrary.reference_tensor_cache import CacheUnavailable

MAX_NODES = 131072
MAX_DEPTH = 24
MAX_HASH_BYTES = 256 * 1024**2


class UnsupportedConditioning(ValueError):
    pass


def _walk(value, tensor_fn, *, max_nodes=MAX_NODES):
    """Encode only a bounded tree of plain containers, scalars and tensors."""
    import torch
    nodes = 0

    def visit(v, depth):
        nonlocal nodes
        nodes += 1
        if depth > MAX_DEPTH or nodes > max_nodes:
            raise UnsupportedConditioning("Conditioning tree exceeds budget")
        if type(v) in (type(None), bool, int, str):
            if isinstance(v, str) and len(v) > 65536:
                raise UnsupportedConditioning("String exceeds budget")
            return ["scalar", v]
        if type(v) is float and math.isfinite(v):
            return ["scalar", v]
        if isinstance(v, torch.Tensor):
            return ["tensor", tensor_fn(v)]
        if type(v) in (tuple, list):
            return ["tuple" if type(v) is tuple else "list",
                    [visit(x, depth + 1) for x in v]]
        if type(v) is dict and all(type(k) is str and len(k) <= 256 for k in v):
            # Preserve ordering: some tokenizers use ordered reference groups.
            return ["dict", [[k, visit(x, depth + 1)] for k, x in v.items()]]
        raise UnsupportedConditioning("Unsupported conditioning metadata")

    return visit(value, 0)


def _restore(structure, tensors):
    seen = 0

    def visit(node, depth):
        nonlocal seen
        seen += 1
        if depth > MAX_DEPTH or seen > MAX_NODES:
            raise ValueError("Cached conditioning exceeds tree budget")
        if type(node) is not list or len(node) != 2:
            raise ValueError("Invalid conditioning tree")
        kind, value = node
        if kind == "tensor" and type(value) is str and value in tensors:
            return tensors[value]
        if kind == "scalar" and (type(value) in (type(None), bool, int, str)
                or type(value) is float and math.isfinite(value)):
            return value
        if kind in ("list", "tuple") and type(value) is list:
            items = [visit(x, depth + 1) for x in value]
            return tuple(items) if kind == "tuple" else items
        if kind == "dict" and type(value) is list:
            result = {}
            for entry in value:
                if type(entry) is not list or len(entry) != 2 or type(entry[0]) is not str or entry[0] in result:
                    raise ValueError("Invalid conditioning dictionary")
                result[entry[0]] = visit(entry[1], depth + 1)
            return result
        raise ValueError("Invalid conditioning tree")

    return visit(structure, 0)


def _token_key(tokens, identity):
    import torch
    total = 0
    def tensor_key(t):
        nonlocal total
        if (t.device.type != "cpu" or t.layout != torch.strided or t.is_nested
                or not t.is_contiguous() or t.dtype not in
                (torch.float32, torch.float16, torch.bfloat16, torch.int64,
                 torch.int32, torch.int16, torch.uint8, torch.bool)):
            raise UnsupportedConditioning("Unsupported input tensor")
        total += t.numel() * t.element_size()
        if total > MAX_HASH_BYTES:
            raise UnsupportedConditioning("Input tensor budget exceeded")
        h = sha256()
        flat = t.detach().reshape(-1)
        for start in range(0, flat.numel(), 262144):
            b = flat[start:start + 262144]
            if b.is_floating_point() and not torch.isfinite(b).all().item():
                raise UnsupportedConditioning("Nonfinite input tensor")
            h.update(memoryview(b.view(torch.uint8).numpy()).cast("B"))
        return [str(t.dtype), list(t.shape), h.hexdigest()]

    tree = _walk(tokens, tensor_key)
    try:
        return digest({"schema": 1, "kind": "native-clip-conditioning",
                       "family": identity.family, "weights": identity.weights,
                       "configuration": identity.configuration, "tokens": tree})
    except (ValueError, OverflowError) as exc:
        raise UnsupportedConditioning("Token metadata exceeds budget") from exc


def _pack(output, max_bytes):
    import torch
    tensors = {}
    size = 0
    def add(t):
        nonlocal size
        if (t.device.type != "cpu" or not t.is_contiguous()
                or t.layout != torch.strided or t.is_nested
                or t.dtype not in (torch.float16, torch.bfloat16, torch.float32,
                                   torch.int64, torch.int32, torch.int16, torch.uint8, torch.bool)
                or t.ndim < 1 or t.ndim > 5 or t.numel() == 0):
            raise UnsupportedConditioning("Unsupported output tensor")
        size += t.numel() * t.element_size()
        if size > max_bytes or len(tensors) >= 32:
            raise UnsupportedConditioning("Output exceeds budget")
        name = f"t{len(tensors)}"
        tensors[name] = t
        return name
    tree = _walk(output, add, max_nodes=1024)
    if not tensors:
        raise UnsupportedConditioning("No output tensors")
    # Check before storage: native output remains usable if metadata is too large.
    if len(json.dumps(tree, ensure_ascii=True, separators=(",", ":"))) > 8192:
        raise UnsupportedConditioning("Output metadata exceeds budget")
    return tree, tensors


def _native_device():
    from comfy.model_management import intermediate_device
    return intermediate_device()


class CachedCLIP:
    """Request-scoped proxy for default native scheduled conditioning.

    Tokenization stays native. No hooks, no global patch, no vision-only split.
    A valid loaded-encoder binding and CPU intermediate device are mandatory.
    """
    def __init__(self, clip, binding, cache, device=_native_device):
        self.clip, self.binding, self.cache, self.device = clip, binding, cache, device
        self.hits = self.misses = self.bypasses = 0

    def __getattr__(self, name):
        return getattr(self.clip, name)

    def _cache_identity(self, identity):
        return identity

    def _encode(self, tokens, *args, **kwargs):
        return self.clip.encode_from_tokens_scheduled(tokens, *args, **kwargs)

    def encode_from_tokens_scheduled(self, tokens, *args, **kwargs):
        import torch
        identity = self.binding.require(self.clip)
        if args or kwargs or torch.device(self.device()).type != "cpu":
            self.bypasses += 1
            return self._encode(tokens, *args, **kwargs)
        try:
            key = _token_key(tokens, self._cache_identity(identity))
        except UnsupportedConditioning:
            self.bypasses += 1
            return self._encode(tokens)
        try:
            hit = self.cache.get_bundle(key)
        except (OSError, CacheUnavailable):
            self.bypasses += 1
            return self._encode(tokens)
        if hit is not None:
            self.hits += 1
            return _restore(*hit)
        self.misses += 1
        output = self._encode(tokens)
        # Recheck state after native call before publishing any result.
        self.binding.require(self.clip)
        try:
            tree, tensors = _pack(output, self.cache.max_entry_bytes)
            self.cache.put_bundle(key, tree, tensors)
        except (UnsupportedConditioning, CacheUnavailable, OSError):
            self.bypasses += 1
        return output


class AlignedCLIP(CachedCLIP):
    """Use a bound encoder and pinned projection without mutating a shared CLIP.

    Tokenization, prompt formatting and hidden-layer selection are supplied by the
    admitted donor configuration. Metadata requires an explicit target contract.
    """
    def __init__(self, clip, binding, cache, alignment, *, passthrough=(),
                 auxiliary=None, device=_native_device):
        super().__init__(clip, binding, cache, device)
        self.alignment = alignment
        self.passthrough = frozenset(passthrough)
        self.auxiliary = dict(auxiliary or {})
        donor = binding.require(clip)
        for projection in (alignment, *self.auxiliary.values()):
            if (projection.donor != donor or projection.target != alignment.target
                    or projection.token_contract != alignment.token_contract or not projection.key_digest):
                raise ValueError("Projected conditioning requires pinned maps for this encoder route")
        if self.passthrough & self.auxiliary.keys():
            raise ValueError("Ambiguous conditioning metadata contract")
        self.identity = EncoderIdentity(donor.family, donor.weights, digest({
            "projection_schema": 1, "donor": asdict(donor), "target": asdict(alignment.target),
            "key": alignment.key_digest, "token_contract": alignment.token_contract,
            "projection_device": alignment.weight.device.type, "passthrough": sorted(self.passthrough),
            "auxiliary": {name: [p.key_digest, p.weight.device.type] for name, p in self.auxiliary.items()},
        }))

    def _cache_identity(self, identity):
        return self.identity

    def __getattr__(self, name):
        # Native patching/configuration methods can return or mutate the raw
        # donor. Keep the projected route limited to conditioning operations.
        raise AttributeError(f"Aligned encoder does not expose {name}")

    def tokenize(self, text, return_word_ids=False, **kwargs):
        self.binding.require(self.clip)
        return self.clip.tokenize(text, return_word_ids=return_word_ids, **kwargs)

    def encode_from_tokens(self, tokens, return_pooled=False, return_dict=False):
        kwargs = {"unprojected": True} if return_pooled == "unprojected" else {}
        rows = self.encode_from_tokens_scheduled(tokens, **kwargs)
        if len(rows) != 1:
            raise ValueError("Use scheduled encoding for multiple conditioning entries")
        states, metadata = rows[0]
        if return_dict:
            return {**metadata, "cond": states}
        return (states, metadata.get("pooled_output")) if return_pooled else states

    def encode(self, text):
        return self.encode_from_tokens(self.tokenize(text))

    def _prepare_row(self, states, metadata, tokens):
        return states, metadata

    def _finish_row(self, states, metadata):
        return [states, metadata]

    def _encode(self, tokens, *args, **kwargs):
        rows = super()._encode(tokens, *args, **kwargs)
        projection = self.alignment

        def apply(tensor, route):
            device = tensor.device
            return route.apply(tensor.to(route.weight.device), route.donor, route.target,
                               route.token_contract).to(device)

        result = []
        for states, metadata in rows:
            states, metadata = self._prepare_row(states, metadata, tokens)
            projected = {k: metadata[k] for k in self.passthrough if k in metadata}
            for key, route in self.auxiliary.items():
                if key not in metadata or metadata[key] is None:
                    raise ValueError(f"Donor conditioning is missing {key}")
                projected[key] = apply(metadata[key], route)
            unknown = {k for k, v in metadata.items() if v is not None} - projected.keys()
            if unknown:
                raise ValueError(f"Unverified target metadata: {', '.join(sorted(unknown))}")
            projected.setdefault("pooled_output", None)
            result.append(self._finish_row(apply(states, projection), projected))
        return result
