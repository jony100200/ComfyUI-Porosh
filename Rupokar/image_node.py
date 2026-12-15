"""Text-to-image via Rupokar; ComfyUI does not load diffusion weights."""
import base64
import io
import os
import time
import numpy as np
import torch
from PIL import Image
from .native_transport import http_json

class PoroshRupokarImageGenerate:
    CATEGORY = "Porosh/Rupokar"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE",)
    DESCRIPTION = "Generate stills using the persistent local Rupokar backend."
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "server_url": ("STRING", {"default": os.getenv("RUPOKAR_SERVER_URL", "http://127.0.0.1:1234")}),
            "recipe": ("STRING", {"default": "anima-q6k"}),
            "prompt": ("STRING", {"multiline": True}),
            "width": ("INT", {"default": 512, "min": 256, "max": 2048, "step": 32}),
            "height": ("INT", {"default": 512, "min": 256, "max": 2048, "step": 32}),
            "steps": ("INT", {"default": 20, "min": 1, "max": 100}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647})}}
    def generate(self, server_url, recipe, prompt, width, height, steps, seed):
        from comfy import model_management as mm
        base = server_url.rstrip("/") + "/rupokar/v1/jobs"
        job = http_json(base, {"contract": "rupokar.job/1", "mode": "img_gen",
            "task": "txt2img", "model": {"recipe": recipe},
            "params": {"prompt": prompt, "width": width, "height": height, "steps": steps, "seed": seed}})
        jid = job["id"]
        deadline = time.monotonic() + 3600
        try:
            while time.monotonic() < deadline:
                mm.throw_exception_if_processing_interrupted()
                state = http_json(base + "/" + jid)
                if state.get("status") == "completed":
                    images = []
                    for out in state["result"]["outputs"]:
                        if out.get("kind") == "image":
                            with Image.open(io.BytesIO(base64.b64decode(out["b64_json"], validate=True))) as im:
                                images.append(torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0))
                    if not images:
                        raise RuntimeError("No image returned")
                    return (torch.stack(images),)
                if state.get("status") in ("failed", "cancelled"):
                    raise RuntimeError(str(state.get("error", state)))
                time.sleep(0.5)
            raise TimeoutError("Rupokar image job timed out")
        except BaseException:
            try:
                http_json(base + "/" + jid + "/cancel", {})
            except Exception:
                pass
            raise
