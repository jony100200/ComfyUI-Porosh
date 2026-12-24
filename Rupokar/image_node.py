"""Image generation and editing via a local Rupokar server; ComfyUI loads zero diffusion weights."""
import base64
import io
import os
import time
import numpy as np
import torch
from PIL import Image
from .native_transport import http_json


def _tensor_to_png_b64(image: torch.Tensor) -> str:
    arr = image[0].detach().cpu().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).numpy()
    buf = io.BytesIO()
    Image.fromarray(arr[:, :, :3], mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class PoroshRupokarImageGenerate:
    CATEGORY = "Porosh/Rupokar"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE",)
    DESCRIPTION = "Generate or edit stills using the local Rupokar server (`rupokar serve`)."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "server_url": ("STRING", {"default": os.getenv("RUPOKAR_SERVER_URL", "http://127.0.0.1:18427")}),
                "recipe": (
                    [
                        "auto",
                        "zimage-turbo-w4a8",
                        "zimage-turbo-q5",
                        "anima-q6k",
                        "flux2-klein-4b-q5",
                        "krea2-turbo-q5",
                        "minimax-h3-image-molmo-q5",
                    ],
                ),
                "task": (["txt2img", "img2img", "edit"],),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 768, "min": 256, "max": 2048, "step": 32}),
                "height": ("INT", {"default": 768, "min": 256, "max": 2048, "step": 32}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 64}),
                "cfg_scale": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 20.0, "step": 0.1}),
                "sampler": (["euler", "euler_a", "dpm++2m", "heun", "lcm"], {"default": "euler"}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
            },
            "optional": {
                "init_image": ("IMAGE",),
                "lora_name": ("STRING", {"default": ""}),
                "lora_strength": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
        }

    def generate(
        self,
        server_url,
        recipe,
        task,
        prompt,
        negative_prompt,
        width,
        height,
        steps,
        cfg_scale,
        sampler,
        seed,
        init_image=None,
        lora_name="",
        lora_strength=0.8,
    ):
        from comfy import model_management as mm
        base = server_url.rstrip("/") + "/rupokar/v1/jobs"
        model_pick = {"role": "draft"} if recipe == "auto" else {"recipe": recipe}
        params = {
            "prompt": prompt,
            "width": int(width),
            "height": int(height),
            "seed": int(seed),
            "output_format": "png",
            "sample_params": {
                "sample_method": sampler,
                "sample_steps": int(steps),
                "guidance": {"txt_cfg": float(cfg_scale)},
            },
        }
        if negative_prompt.strip():
            params["negative_prompt"] = negative_prompt.strip()
        if init_image is not None:
            b64 = _tensor_to_png_b64(init_image)
            if task == "edit":
                params["ref_images"] = [b64]
            else:
                params["init_image"] = b64
        if lora_name.strip():
            params["lora"] = [{"path": lora_name.strip(), "multiplier": float(lora_strength)}]
        job = http_json(base, {"contract": "rupokar.job/1", "mode": "img_gen", "task": task, "model": model_pick, "params": params})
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
