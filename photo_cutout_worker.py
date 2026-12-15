"""Optional lightweight CPU selection. Reuse installed U2Net via rembg.
No downloads. Run in an explicitly configured isolated Python if needed.
"""
import os
import sys
import io
from pathlib import Path
import numpy as np
from PIL import Image

MAX_PIXELS=8_388_608
MAX_BYTES=48*1024*1024

def predict(image):
    import onnxruntime as ort
    if not hasattr(ort,"InferenceSession") or not hasattr(ort,"SessionOptions"):
        raise RuntimeError("ONNX Runtime is incomplete; configure an isolated CPU runtime")
    from rembg.sessions.u2net import U2netSession
    home=Path(os.environ.get("U2NET_HOME",str(Path.home()/".u2net")))
    model=home/"u2net.onnx"
    if not model.is_file():
        raise RuntimeError("Local U2Net checkpoint missing; no automatic downloads")
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    session=ort.InferenceSession(str(model),sess_options=options,providers=["CPUExecutionProvider"])
    helper=U2netSession.__new__(U2netSession);helper.inner_session=session
    return helper.predict(image.convert("RGB"))[0]

def run_png(raw):
    if len(raw)>MAX_BYTES:raise ValueError("Input exceeds CPU cutout byte budget")
    with Image.open(io.BytesIO(raw)) as image:
        if image.format!="PNG" or not 0<image.width*image.height<=MAX_PIXELS:
            raise ValueError("Expected bounded PNG")
        result=predict(image)
        if result.size!=image.size:raise RuntimeError("Mask geometry mismatch")
        b=io.BytesIO();result.convert("L").save(b,format="PNG");return b.getvalue()

if __name__=="__main__":
    try:sys.stdout.buffer.write(run_png(sys.stdin.buffer.read(MAX_BYTES+1)))
    except Exception as exc:
        print(str(exc),file=sys.stderr);sys.exit(1)
