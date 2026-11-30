"""KS Motion Check — CPU-only ComfyUI node; no weights or video alteration."""
import json
from .motion import inspect

class KSMotionInspector:
    CATEGORY="KS/Video Detail"
    RETURN_TYPES=("IMAGE","STRING","INT")
    RETURN_NAMES=("unchanged_video","motion_report_json","flagged_frame_count")
    FUNCTION="run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"images":("IMAGE",),"fps":("FLOAT",{"default":24.,"min":1.,"max":120.}),"preview_max_side":("INT",{"default":320,"min":128,"max":640,"step":32}),"fast_motion_fraction":("FLOAT",{"default":.025,"min":.005,"max":.2,"step":.005})}}
    def run(self,images,fps,preview_max_side,fast_motion_fraction):
        if images.ndim!=4 or images.shape[-1]!=3: raise ValueError("Expected BHWC RGB video")
        # Only one frame is transferred at a time; never clone the whole clip.
        frames=(frame.detach().to(device="cpu",dtype=__import__("torch").float32).numpy() for frame in images)
        report=inspect(frames,fps,preview_max_side,fast_motion_fraction)
        return images,json.dumps(report,indent=2,allow_nan=False),len(report["flagged_frames"])

NODE_CLASS_MAPPINGS={"KSMotionInspector":KSMotionInspector}
NODE_DISPLAY_NAME_MAPPINGS={"KSMotionInspector":"KS Motion Inspector (CPU, no model)"}

from .regional import KSDeterministicEnhance, KSAdaptiveRegion, KSReviewedRepairGate
from .temporal import KSTemporalRepairBlend
for _cls,_label in [(KSDeterministicEnhance,"KS Deterministic Enhance (CPU)"),(KSAdaptiveRegion,"KS Adaptive Region (Size Fade)"),(KSReviewedRepairGate,"KS Reviewed Repair Gate (Lazy)"),(KSTemporalRepairBlend,"KS Temporal Repair Blend (CPU)")]:
    NODE_CLASS_MAPPINGS[_cls.__name__]=_cls
    NODE_DISPLAY_NAME_MAPPINGS[_cls.__name__]=_label
