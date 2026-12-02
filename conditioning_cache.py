"""Exact CPU conditioning cache for native CLIP calls; unsupported trees bypass."""
from hashlib import sha256
import json
import math

if __package__:
    from .reference_manifest import digest
    from .reference_tensor_cache import CacheUnavailable
else:
    from reference_manifest import digest
    from reference_tensor_cache import CacheUnavailable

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

    def encode_from_tokens_scheduled(self, tokens, *args, **kwargs):
        import torch
        identity = self.binding.require(self.clip)
        if args or kwargs or torch.device(self.device()).type != "cpu":
            self.bypasses += 1
            return self.clip.encode_from_tokens_scheduled(tokens, *args, **kwargs)
        try:
            key = _token_key(tokens, identity)
        except UnsupportedConditioning:
            self.bypasses += 1
            return self.clip.encode_from_tokens_scheduled(tokens)
        hit = self.cache.get_bundle(key)
        if hit is not None:
            self.hits += 1
            return _restore(*hit)
        self.misses += 1
        output = self.clip.encode_from_tokens_scheduled(tokens)
        # Recheck state after native call before publishing any result.
        self.binding.require(self.clip)
        try:
            tree, tensors = _pack(output, self.cache.max_entry_bytes)
            self.cache.put_bundle(key, tree, tensors)
        except (UnsupportedConditioning, CacheUnavailable):
            self.bypasses += 1
        return output
