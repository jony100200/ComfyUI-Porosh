"""Small, deterministic photo tools; no model or legacy-pack dependency."""
from __future__ import annotations

import math
import torch

MAX_BATCH_PIXELS = 16_777_216


class PoroshPhotoAdjust:
    CATEGORY = "Porosh/05 Photo Studio"
    DESCRIPTION = "Adjust brightness, contrast, saturation and gamma on CPU. Optional mask restricts edits; white = edit. Preserves opacity."
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "brightness": ("FLOAT", {"default": 1., "min": 0., "max": 3., "step": .05}),
            "contrast": ("FLOAT", {"default": 1., "min": 0., "max": 3., "step": .05}),
            "saturation": ("FLOAT", {"default": 1., "min": 0., "max": 3., "step": .05}),
            "gamma": ("FLOAT", {"default": 1., "min": .1, "max": 3., "step": .05}),
            "strength": ("FLOAT", {"default": 1., "min": 0., "max": 1., "step": .05}),
        }, "optional": {"mask": ("MASK", {"tooltip": "White = edit; black = preserve. One mask or one per image."})}}

    def run(self, image, brightness=1., contrast=1., saturation=1., gamma=1., strength=1., mask=None):
        if (not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[-1] not in (3, 4)
                or not image.is_floating_point() or not 0 < math.prod(image.shape[:3]) <= MAX_BATCH_PIXELS):
            raise ValueError("Expected bounded BHWC RGB/RGBA batch; split large batches")
        b, h, w, _ = image.shape
        for v, lo, hi in ((brightness, 0, 3), (contrast, 0, 3), (saturation, 0, 3), (gamma, .1, 3), (strength, 0, 1)):
            if not math.isfinite(v) or not lo <= v <= hi:
                raise ValueError("Invalid adjustment")
        if mask is not None:
            if (not isinstance(mask, torch.Tensor) or mask.ndim != 3
                    or mask.shape[0] not in (1, b) or tuple(mask.shape[1:]) != (h, w)
                    or not mask.is_floating_point()):
                raise ValueError("Mask must align and have one or B frames")
        source = image.detach().to(device="cpu", dtype=torch.float32)
        if not torch.isfinite(source).all() or source.min() < 0 or source.max() > 1:
            raise ValueError("Expected finite image values in [0, 1]")
        if mask is not None:
            mask = mask.detach().to(device="cpu", dtype=torch.float32)
            if not torch.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1:
                raise ValueError("Expected finite mask values in [0, 1]")
        if strength == 0 or (brightness, contrast, saturation, gamma) == (1., 1., 1., 1.):
            return (image,)
        out = source.clone()
        luma_weights = source.new_tensor([.2126, .7152, .0722])
        for i in range(b):
            # Pointwise operations can use bounded row strips without seams.
            rows=max(1,262144//w)
            for y in range(0,h,rows):
                rgb=source[i,y:y+rows,:,:3]
                adjusted=rgb*brightness
                adjusted=(adjusted-.5)*contrast+.5
                luma=(adjusted*luma_weights).sum(dim=-1,keepdim=True)
                adjusted=(luma+saturation*(adjusted-luma)).clamp(0,1).pow(1/gamma)
                weight=strength if mask is None else mask[0 if mask.shape[0]==1 else i,y:y+rows,:,None]*strength
                out[i,y:y+rows,:,:3]=torch.lerp(rgb,adjusted,weight)
        return (out,)


NODE_CLASS_MAPPINGS = {"PoroshPhotoAdjust": PoroshPhotoAdjust}
NODE_DISPLAY_NAME_MAPPINGS = {"PoroshPhotoAdjust": "Photo Adjust (CPU)"}
