"""Experimental H3 still-reference VAE adapter; native conditioning stays intact."""
from hashlib import sha256

if __package__:
    from ..ReferenceLibrary.reference_manifest import EncoderIdentity, digest
    from ..ReferenceLibrary.reference_tensor_cache import TensorCache, CacheUnavailable
else:
    from ReferenceLibrary.reference_manifest import EncoderIdentity, digest
    from ReferenceLibrary.reference_tensor_cache import TensorCache, CacheUnavailable

MAX_PIXELS = 16_777_216
MAX_WIDTH = 8192


def pixel_key(pixels, encoder):
    """Hash actual native-preprocessed RGB; bounded row copies for strided data."""
    import torch
    if (not isinstance(pixels, torch.Tensor) or pixels.device.type != "cpu"
            or pixels.layout != torch.strided or pixels.is_nested
            or pixels.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or pixels.ndim != 4 or pixels.shape[0] != 1 or pixels.shape[-1] != 3):
        raise ValueError("Expected a single CPU RGB reference")
    _, h, w, _ = pixels.shape
    if not (0 < h <= MAX_WIDTH and 0 < w <= MAX_WIDTH and h * w <= MAX_PIXELS):
        raise ValueError("Reference exceeds pixel budget")
    hsh = sha256()
    view = pixels.detach()
    for start in range(0, h, 32):
        block = view[:, start:start+32].contiguous()
        if not torch.isfinite(block).all().item():
            raise ValueError("Nonfinite reference pixels")
        hsh.update(memoryview(block.view(torch.uint8).numpy()).cast("B"))
    return digest({"schema": 1, "kind": "h3-still-vae",
                   "family": encoder.family, "weights": encoder.weights,
                   "configuration": encoder.configuration,
                   "shape": list(pixels.shape), "dtype": str(pixels.dtype),
                   "pixels": hsh.hexdigest()})


def _validate_latent(z, pixels):
    import torch
    h, w = pixels.shape[1:3]
    if (not isinstance(z, torch.Tensor) or z.is_nested
            or z.ndim not in (4, 5) or z.shape[:2] != (1, 24)
            or (z.ndim == 5 and z.shape[2] != 1)
            or z.shape[-2:] != (h // 16, w // 16)):
        raise ValueError("Unexpected H3 still-reference latent layout")
    return z


class CachedH3StillVAE:
    """Per-call proxy supporting CPU input/output caching.

    The identity must describe the bound native VAE, including execution
    precision, model/runtime revision and any tiled-encoding settings.
    Unsupported devices/shapes use the unchanged native encoder.
    """
    def __init__(self, vae, encoder, cache, binding=None):
        if not isinstance(encoder, EncoderIdentity) or encoder.family not in (
                "h3-image", "h3-video", "ph3-image"):
            raise ValueError("Expected an explicit H3 VAE identity")
        if not isinstance(cache, TensorCache):
            raise ValueError("Expected TensorCache")
        self.vae, self.encoder, self.cache = vae, encoder, cache
        self.binding = binding
        self.hits = self.misses = self.bypasses = 0

    def __getattr__(self, name):
        return getattr(self.vae, name)

    def encode(self, pixels, *args, **kwargs):
        import torch
        if self.binding is not None and self.binding.require(self.vae) != self.encoder:
            raise ValueError('VAE binding identity mismatch')
        if (args or kwargs or not isinstance(pixels, torch.Tensor)
                or pixels.device.type != "cpu" or pixels.ndim != 4
                or pixels.shape[0] != 1 or pixels.shape[-1] != 3
                or not 0 < pixels.shape[1] <= MAX_WIDTH
                or not 0 < pixels.shape[2] <= MAX_WIDTH
                or pixels.shape[1] * pixels.shape[2] > MAX_PIXELS
                or pixels.shape[1] % 32 or pixels.shape[2] % 32
                or pixels.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                or getattr(self.vae, "output_device", None) is None
                or torch.device(self.vae.output_device).type != "cpu"):
            self.bypasses += 1
            return self.vae.encode(pixels, *args, **kwargs)
        key = pixel_key(pixels, self.encoder)
        cached = self.cache.get(key)
        if cached is not None:
            self.hits += 1
            return _validate_latent(cached, pixels)
        self.misses += 1
        z = _validate_latent(self.vae.encode(pixels), pixels)
        if self.binding is not None:
            self.binding.require(self.vae)
        if z.device.type != "cpu":
            raise ValueError("VAE output device changed from its declared CPU contract")
        if z.is_contiguous():
            try:
                self.cache.put(key, z)
            except CacheUnavailable:
                pass  # capacity/lock failure does not degrade generation
        return z


def h3_image_conditioning(clip, vae, encoder, cache, prompt, width, height,
                          images=None, *, native_execute=None, vae_binding=None, clip_binding=None):
    """Delegate native H3 image path. Keep CLIP vision and prompt semantics."""
    if encoder.family != "h3-image":
        raise ValueError("H3 image path requires the H3 image VAE identity")
    if native_execute is None and vae_binding is None:
        raise ValueError('Native cached H3 requires explicit VAE admission')
    proxy = CachedH3StillVAE(vae, encoder, cache, vae_binding)
    clip = _bound_clip(clip, clip_binding, cache)
    if native_execute is None:
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageConditioning
        native_execute = MiniMaxH3ImageConditioning.execute
    out = native_execute(clip=clip, prompt=prompt, width=width, height=height,
                         vae=proxy, images=images)
    return out, _stats(proxy)


def _stats(proxy):
    return {"hits": proxy.hits, "misses": proxy.misses, "bypasses": proxy.bypasses}


def h3_video_conditioning(clip, vae, encoder, cache, prompt, width, height, length,
                          *, ref_image_size="match", audio_vae=None, ref_images=None,
                          ref_videos=None, ref_video_audios=None, ref_audios=None,
                          native_execute=None, vae_binding=None, clip_binding=None):
    """Native Ref2VA; only still images use the cache, video/audio pass through."""
    if encoder.family != "h3-video":
        raise ValueError("H3 video path requires the H3 video VAE identity")
    if native_execute is None and vae_binding is None:
        raise ValueError('Native cached H3 requires explicit VAE admission')
    proxy = CachedH3StillVAE(vae, encoder, cache, vae_binding)
    clip = _bound_clip(clip, clip_binding, cache)
    if native_execute is None:
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo
        native_execute = MiniMaxH3ReferenceToVideo.execute
    out = native_execute(clip=clip, prompt=prompt, width=width, height=height,
                         length=length, ref_image_size=ref_image_size, vae=proxy,
                         audio_vae=audio_vae, ref_images=ref_images,
                         ref_videos=ref_videos, ref_video_audios=ref_video_audios,
                         ref_audios=ref_audios)
    return out, _stats(proxy)


def _bound_clip(clip, binding, cache):
    if binding is None:
        return clip
    if __package__:
        from .conditioning_cache import CachedCLIP
    else:
        from Encoders.conditioning_cache import CachedCLIP
    binding.require(clip)
    return CachedCLIP(clip, binding, cache)
