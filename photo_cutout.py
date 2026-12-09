"""Thin graph adapter for the optional CPU subject selection."""
import os
from pathlib import Path
import subprocess
import numpy as np
import torch
from .photo_edit import rgb_photo
from .photo_io import encode_bytes,decode_bytes
from .photo_cutout_worker import run_png,MAX_BYTES

class PoroshPhotoCutout:
    CATEGORY="Porosh/05 Photo Studio"
    DESCRIPTION="Lightweight U2Net CPU foreground selection. No download. Review the soft mask before applying it. Uses existing rembg/ONNX or an operator-configured isolated CPU Python."
    RETURN_TYPES=("MASK",)
    RETURN_NAMES=("foreground_opacity",)
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):return {"required":{"image":("IMAGE",)}}
    def run(self,image):
        rgb=rgb_photo(image[...,:3])
        raw=encode_bytes(rgb,"RGB",8)
        runtime=os.environ.get("POROSH_CPU_PYTHON","").strip()
        if runtime:
            exe=Path(runtime)
            if not exe.is_absolute() or not exe.is_file():raise ValueError("Invalid operator-configured POROSH_CPU_PYTHON")
            # Runtime is selected by server operator, never by graph/browser input.
            env={**os.environ,"OMP_NUM_THREADS":"2","PYTHONDONTWRITEBYTECODE":"1"}
            try:
                p=subprocess.run([str(exe),"-B",str(Path(__file__).with_name("photo_cutout_worker.py"))],
                    input=raw,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=120,env=env,check=False)
            except subprocess.TimeoutExpired as exc:raise RuntimeError("CPU cutout exceeded 120 seconds") from exc
            if p.returncode!=0:raise RuntimeError("CPU cutout failed: "+p.stderr.decode("utf-8","replace")[-500:])
            if len(p.stdout)>MAX_BYTES:raise RuntimeError("Mask exceeds byte budget")
            out=p.stdout
        else:
            try:out=run_png(raw)
            except (ImportError,AttributeError) as exc:raise RuntimeError("Install a working CPU rembg/ONNX runtime or configure POROSH_CPU_PYTHON") from exc
        mask=decode_bytes(out,"L")
        if mask.shape!=rgb.shape[:2]:raise RuntimeError("CPU mask geometry mismatch")
        return (torch.from_numpy(np.ascontiguousarray(mask))[None],)

NODE_CLASS_MAPPINGS={"PoroshPhotoCutout":PoroshPhotoCutout}
NODE_DISPLAY_NAME_MAPPINGS={"PoroshPhotoCutout":"Photo Cutout (CPU)"}
