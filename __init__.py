"""Porosh: unified registration preserving existing workflow class IDs."""
from . import KSRegionalDetail, KSVideoDetail, KSMotionCheck, preparation, understanding, super_resolution
NODE_CLASS_MAPPINGS={}
NODE_DISPLAY_NAME_MAPPINGS={}
for module in (KSRegionalDetail, KSVideoDetail, KSMotionCheck, preparation, understanding, super_resolution):
    duplicate=set(NODE_CLASS_MAPPINGS)&set(module.NODE_CLASS_MAPPINGS)
    if duplicate: raise RuntimeError(f"Duplicate KS node IDs: {sorted(duplicate)}")
    NODE_CLASS_MAPPINGS.update(module.NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(module.NODE_DISPLAY_NAME_MAPPINGS)

# Keep old IDs for saved workflows; organize specialist tools outside common path.
categories={
    "KSPromptUnderstanding":"Porosh/00 Prepare",
    "KSPromptPrepare":"Porosh/00 Prepare",
    "KSReferenceFolder":"Porosh/00 Prepare",
    "KSResolutionPlan":"Porosh/00 Prepare",
    "KSRegionCrop":"Porosh/01 Regions",
    "KSSelectiveStitch":"Porosh/01 Regions",
    "KSVideoCharacterCrop":"Porosh/01 Regions",
    "KSVideoCharacterStitch":"Porosh/01 Regions",
    "KSDeterministicEnhance":"Porosh/02 Enhance",
    "KSSuperResolutionPlan":"Porosh/02 Enhance",
    "KSImageSuperResolution":"Porosh/02 Enhance",
    "KSAdaptiveRegion":"Porosh/02 Enhance",
    "KSTemporalRepairBlend":"Porosh/02 Enhance",
    "KSReviewedRepairGate":"Porosh/03 Review",
    "KSMotionInspector":"Porosh/03 Review",
    "KSRegionStitch":"Porosh/90 Compatibility",
    "KSCandidateGate":"Porosh/04 Specialist",
    "KSVideoManualRegion":"Porosh/04 Specialist",
    "KSPoseCrop":"Porosh/04 Specialist",
    "KSCharacterReferenceCompare":"Porosh/04 Specialist",
    "KSHandLandmarks":"Porosh/04 Specialist",
}
for key,cls in NODE_CLASS_MAPPINGS.items():
    cls.CATEGORY=categories.get(key,"Porosh/04 Specialist")
    display=NODE_DISPLAY_NAME_MAPPINGS.get(key,key)
    NODE_DISPLAY_NAME_MAPPINGS[key]="Porosh "+(display[3:] if display.startswith("KS ") else display)

# Character sheet built in Rust (porosh_native wheel); the node loads without the wheel and says what to install.
from . import native_sheet
for _key, _cls in native_sheet.NODE_CLASS_MAPPINGS.items():
    if _key in NODE_CLASS_MAPPINGS:
        raise RuntimeError("Duplicate Porosh node registration: "+_key)
    NODE_CLASS_MAPPINGS[_key] = _cls
NODE_DISPLAY_NAME_MAPPINGS.update({k:"Porosh "+v for k,v in native_sheet.NODE_DISPLAY_NAME_MAPPINGS.items()})

WEB_DIRECTORY = "./web"

# Run capture: per-node timing and memory of each run, read at /porosh/capture/*. Server process only.
try:
    from server import PromptServer as _CaptureServer
except ImportError:
    _CaptureServer = None
if _CaptureServer is not None and getattr(_CaptureServer, "instance", None) is not None:
    from . import run_capture
    run_capture.install(_CaptureServer.instance)
