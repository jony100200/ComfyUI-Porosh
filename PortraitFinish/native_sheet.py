"""Porosh Character Sheet: labelled grid of views, built in Rust (porosh_native, PyO3).

Thin ComfyUI wrapper; the work (parallel Lanczos shrink, layout, text) runs natively with the
Python interpreter lock released. Pictures cross as 8-bit RGB.
"""
from __future__ import annotations

import os

import numpy as np
import torch

try:
    import porosh_native
except ImportError:  # wheel not installed: the node still loads and says what to do
    porosh_native = None

FONT = os.path.join(os.path.dirname(__file__), "..", "Assets", "fonts", "Inter-SemiBold.ttf")


class PoroshCharacterSheet:
    DESCRIPTION = ("Every view on one labelled sheet (title on top, a name under each picture). "
                   "Built in Rust; names are one per line, in the order of the pictures.")
    CATEGORY = "Porosh/02 Character/Sheets"
    FUNCTION = "build"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("sheet",)
    INPUT_IS_LIST = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "names": ("STRING", {"default": "Face\nFront\nSide\nBack", "multiline": True}),
                "title": ("STRING", {"default": ""}),
                "columns": ("INT", {"default": 0, "min": 0, "max": 64, "tooltip": "0 = automatic"}),
                "cell_size": ("INT", {"default": 768, "min": 64, "max": 4096, "step": 16}),
                "gap": ("INT", {"default": 8, "min": 0, "max": 256}),
                "background": (["grey", "dark", "white", "black"],),
            }
        }

    def build(self, images, names, title, columns, cell_size, gap, background):
        if porosh_native is None:
            raise RuntimeError("Porosh Character Sheet needs the porosh_native wheel: "
                               "pip install the porosh_native wheel into ComfyUI's Python (build it from native/, see native/README.md).")
        pictures = []
        for batch in images:  # a list of batches when views come one per run
            a = (batch.detach().cpu().clamp(0, 1).numpy() * 255.0 + 0.5).astype(np.uint8)
            for frame in a:
                pictures.append((frame.tobytes(), frame.shape[1], frame.shape[0], frame.shape[2]))
        labels = [line.strip() for line in names[0].splitlines()]
        data, w, h, c = porosh_native.character_sheet(
            pictures, labels, title[0], FONT, columns=columns[0], cell_size=cell_size[0],
            gap=gap[0], background=background[0])
        sheet = torch.frombuffer(bytearray(data), dtype=torch.uint8).reshape(1, h, w, c).float() / 255.0
        return (sheet,)


NODE_CLASS_MAPPINGS = {"PoroshCharacterSheet": PoroshCharacterSheet}
NODE_DISPLAY_NAME_MAPPINGS = {"PoroshCharacterSheet": "Character Sheet (Rust)"}
