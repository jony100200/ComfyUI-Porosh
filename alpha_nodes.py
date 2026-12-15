"""ComfyUI alpha workflow; optional model packages loaded only on explicit use."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .alpha_core import (MAX_PIXELS, MAX_TEMPORAL_BATCH_PIXELS, refine_edges,
                         stabilize_opacity, trimap_from_alpha, validate)


def _rgb(image: torch.Tensor) -> np.ndarray:
    if (image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] != 3
            or not image.is_floating_point()):
        raise ValueError("Connect one BHWC RGB image; queue batches sequentially")
    if not 0 < image.shape[1] * image.shape[2] <= MAX_PIXELS:
        raise ValueError("Image exceeds 4 Mi pixel processing limit")
    value = image[0].detach().to(device="cpu", dtype=torch.float32).numpy()
    validate(value, np.zeros(value.shape[:2], np.float32))
    return value


def _opacity(mask: torch.Tensor, shape: tuple[int, int]) -> np.ndarray:
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]
    if mask.ndim != 2 or tuple(mask.shape) != shape or not mask.is_floating_point():
        raise ValueError("Connect matching foreground opacity (white = keep)")
    return mask.detach().to(device="cpu", dtype=torch.float32).numpy()


def _local_dir(value: str, label: str) -> Path:
    path = Path(value.strip())
    if not value.strip() or not path.is_absolute() or not path.is_dir():
        raise ValueError(f"Select an existing absolute local {label} directory")
    return path


def _pil(rgb: np.ndarray) -> Image.Image:
    return Image.fromarray(np.rint(rgb * 255).astype(np.uint8), "RGB")


def _outputs(rgb: np.ndarray, alpha: np.ndarray, report: dict):
    validate(rgb, alpha)
    rgb_t = torch.from_numpy(np.ascontiguousarray(rgb))[None]
    alpha_t = torch.from_numpy(np.ascontiguousarray(alpha))[None]
    rgba_t = torch.cat((rgb_t, alpha_t[..., None]), dim=-1)
    return rgb_t, alpha_t, rgba_t, json.dumps(report, allow_nan=False)


def extract_alphaanything(rgb: np.ndarray, description: str, checkpoint: str,
                          base_model: str, device: str, seed: int):
    """Use upstream generative extraction; no silent download or fallback."""
    adapter = _local_dir(checkpoint, "AlphaAnything checkpoint")
    base = _local_dir(base_model, "base model")
    if not description.strip() or len(description) > 4096:
        raise ValueError("Enter a foreground description (max 4096 characters)")
    try:
        from alphaanything import AlphaAnythingPipeline
    except ImportError as exc:
        raise RuntimeError("Install AlphaAnything in the ComfyUI environment first") from exc
    pipeline = AlphaAnythingPipeline.from_pretrained(
        str(adapter), base_model=str(base), device=device, local_files_only=True)
    try:
        result = pipeline(image=_pil(rgb), description=description.strip(), seed=seed)
        if result.mode != "RGBA":
            raise RuntimeError("AlphaAnything did not return RGBA; check adapter task")
        if result.width * result.height > MAX_PIXELS:
            raise ValueError("Extracted image exceeds processing limit")
        values = np.asarray(result, dtype=np.float32) / 255.0
        return values[..., :3], values[..., 3]
    finally:
        del pipeline


def refine_pixelmatte(rgb: np.ndarray, alpha: np.ndarray, checkpoint: str,
                      device: str, radius: int, seed: int, max_side: int):
    """Matte refinement for the aligned original image and its rough opacity."""
    folder = _local_dir(checkpoint, "PixelMatte checkpoint")
    if not (folder / "config.json").is_file() or not (folder / "model.safetensors").is_file():
        raise ValueError("Select the checkpoint folder containing config.json and model.safetensors")
    if not 256 <= max_side <= 2048:
        raise ValueError("PixelMatte max side must be 256..2048")
    tri = trimap_from_alpha(alpha, radius)
    if not np.any(tri == 128):
        return alpha, False
    try:
        from pixelmatte import PixelMattePipeline
    except ImportError as exc:
        raise RuntimeError("Install PixelMatte in the ComfyUI environment first") from exc
    pipeline = PixelMattePipeline.from_pretrained(str(folder), device=device)
    try:
        result = np.asarray(pipeline(_pil(rgb), tri, seed=seed,
                                     max_long_side=max_side), dtype=np.float32)
        validate(rgb, result)
        return result, True
    finally:
        del pipeline


class PoroshAlphaExtract:
    CATEGORY = "Porosh/01 Regions"
    DESCRIPTION = ("Generative object extraction using AlphaAnything. "
                   "Default description selects the principal foreground object. "
                   "Appearance and output dimensions may change; inspect the result.")
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("rgb", "foreground_opacity", "rgba", "report")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "description": ("STRING", {"default": "The main foreground object, including all fine details",
                                        "multiline": True}),
            "checkpoint": ("STRING", {"default": ""}),
            "base_model": ("STRING", {"default": ""}),
            "device": (["cuda", "xpu", "cpu"],),
            "seed": ("INT", {"default": 42, "min": 0, "max": 2**32 - 1}),
        }}

    def run(self, image, description, checkpoint, base_model, device, seed):
        rgb = _rgb(image)
        extracted, alpha = extract_alphaanything(rgb, description, checkpoint,
                                                 base_model, device, seed)
        return _outputs(extracted, alpha, {
            "backend": "AlphaAnything", "status": "review required",
            "source_size": list(rgb.shape[:2]), "result_size": list(alpha.shape),
            "source_pixels_preserved": False,
            "note": "Generative extraction; verify subject identity and geometry."
        })


class PoroshAlphaRefine:
    CATEGORY = "Porosh/01 Regions"
    DESCRIPTION = ("Inspect and repair suspected edge colour contamination without "
                   "eroding opacity. Optional PixelMatte uses an automatically derived trimap.")
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("rgb", "foreground_opacity", "rgba", "report")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "foreground_opacity": ("MASK", {"tooltip": "White = keep; invert ComfyUI Load Image transparency mask."}),
            "mode": (["Detect only", "Colour cleanup", "PixelMatte + cleanup", "Temporal opacity"],),
            "radius": ("INT", {"default": 3, "min": 1, "max": 16}),
            "strength": ("FLOAT", {"default": .75, "min": 0., "max": 1., "step": .05}),
            "threshold": ("FLOAT", {"default": .12, "min": 0., "max": 1., "step": .01}),
        }, "optional": {
            "pixelmatte_checkpoint": ("STRING", {"default": ""}),
            "device": (["cuda", "xpu", "cpu"],),
            "seed": ("INT", {"default": 42, "min": 0, "max": 2**32 - 1}),
            "max_side": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 32}),
        }}

    def run(self, image, foreground_opacity, mode, radius, strength, threshold,
            pixelmatte_checkpoint="", device="cuda", seed=42, max_side=1024):
        if mode == "Temporal opacity":
            mask = foreground_opacity[None] if foreground_opacity.ndim == 2 else foreground_opacity
            if (image.ndim != 4 or image.shape[-1] != 3 or mask.shape != image.shape[:-1]
                    or not image.is_floating_point() or not mask.is_floating_point()):
                raise ValueError("Connect consecutive RGB frames and a matching batch of foreground opacity masks")
            if not 0 < mask.numel() <= MAX_TEMPORAL_BATCH_PIXELS:
                raise ValueError("Use consecutive batches of at most 16 Mi pixels with one overlapping frame")
            rgb_t = image.detach().to(device="cpu", dtype=torch.float32)
            mask_t = mask.detach().to(device="cpu", dtype=torch.float32)
            output, report = stabilize_opacity(rgb_t.numpy(), mask_t.numpy(), radius, strength, threshold)
            opacity = torch.from_numpy(output)
            report.update(mode=mode, status="review required")
            return rgb_t, opacity, torch.cat((rgb_t, opacity[..., None]), dim=-1), json.dumps(report, allow_nan=False)
        rgb = _rgb(image)
        alpha = _opacity(foreground_opacity, rgb.shape[:2])
        validate(rgb, alpha)
        if mode not in ("Detect only", "Colour cleanup", "PixelMatte + cleanup"):
            raise ValueError("Unknown alpha refinement mode")
        rematted = False
        if mode == "PixelMatte + cleanup":
            alpha, rematted = refine_pixelmatte(rgb, alpha, pixelmatte_checkpoint, device,
                                               radius, seed, max_side)
        fixed, report = refine_edges(rgb, alpha, radius, strength, threshold,
                                    repair=mode != "Detect only")
        report.update(mode=mode, rematted=rematted,
                      status="review required")
        return _outputs(fixed, alpha, report)


NODE_CLASS_MAPPINGS = {c.__name__: c for c in (PoroshAlphaExtract, PoroshAlphaRefine)}
NODE_DISPLAY_NAME_MAPPINGS = {"PoroshAlphaExtract": "Alpha Extract",
                              "PoroshAlphaRefine": "Alpha Refine & Inspect"}
