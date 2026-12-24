"""Porosh integration for the released Rupokar local server.

Reuse the shipped HTTP video client; ComfyUI never loads H3 weights in this node.
"""
import os
import time
from . import backend
from .image_node import PoroshRupokarImageGenerate

ENDPOINT = os.environ.get("RUPOKAR_SERVER_URL", "http://127.0.0.1:18427")
DEFAULT_RECIPE = "minimax-h3-fl2va-int4-4step-sol24"
_cache = {
    "when": 0.0,
    "recipes": [DEFAULT_RECIPE, "minimax-h3-fl2va-int4-sol24", "choloman-h3-fitq-200l-sol24", "choloman-h3-w4a8-sol24"],
}


def available_recipes():
    now = time.monotonic()
    if now - _cache["when"] > 20:
        _cache["when"] = now
        try:
            catalog = backend._http_json(ENDPOINT.rstrip("/") + "/rupokar/v1/catalog", timeout=3.0)
            if catalog.get("contract") != "rupokar.catalog/1":
                raise ValueError("unexpected catalog contract")
            ids = [
                item["id"] for item in catalog.get("recipes", [])
                if "video" in item.get("roles", [])
                and item.get("files_ready")
                and (item.get("fit") or {}).get("backend") == "opencl"
            ]
            if ids:
                _cache["recipes"] = sorted(set(ids), key=lambda r: (r != DEFAULT_RECIPE, r))
        except (RuntimeError, ValueError, KeyError, OSError):
            # The node remains discoverable while the local service is offline.
            pass
    return list(_cache["recipes"])


class PoroshRupokarVideoGenerate(backend.RupokarVideoGenerate):
    CATEGORY = "Porosh/Rupokar"
    DESCRIPTION = "Generate H3 video and audio on the independent local Rupokar inference service. Select a ready video recipe."

    @classmethod
    def INPUT_TYPES(cls):
        spec = super().INPUT_TYPES()
        required = spec["required"]
        required["server_url"] = ("STRING", {"default": ENDPOINT})
        required["recipe"] = (available_recipes(),)
        required["frames"] = ("INT", {"default": 124, "min": 5, "max": 192, "step": 17})
        required["steps"] = ("INT", {"default": 4, "min": 1, "max": 32})
        required["teacache"] = ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01})
        required["sparse_attn"] = ("FLOAT", {"default": 5.0, "min": 0.0, "max": 20.0, "step": 0.5})
        return spec


class PoroshRupokarLastFrame(backend.RupokarLastFrame):
    CATEGORY = "Porosh/Rupokar"
    DESCRIPTION = "Pass the final frame to the next Rupokar continuation shot."


NODE_CLASS_MAPPINGS = {
    "PoroshRupokarVideoGenerate": PoroshRupokarVideoGenerate,
    "PoroshRupokarLastFrame": PoroshRupokarLastFrame,
    "PoroshRupokarImageGenerate": PoroshRupokarImageGenerate,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PoroshRupokarVideoGenerate": "Rupokar Video + Audio",
    "PoroshRupokarLastFrame": "Rupokar Last Frame",
    "PoroshRupokarImageGenerate": "Rupokar Image Generate",
}
