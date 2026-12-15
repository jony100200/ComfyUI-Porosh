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

# Optional native Rupokar job service. Native extension loads on request.
from . import Rupokar as _rupokar
for _key, _cls in _rupokar.NODE_CLASS_MAPPINGS.items():
    if _key in NODE_CLASS_MAPPINGS:
        raise RuntimeError("Duplicate Porosh node ID: " + _key)
    NODE_CLASS_MAPPINGS[_key] = _cls
NODE_DISPLAY_NAME_MAPPINGS.update(_rupokar.NODE_DISPLAY_NAME_MAPPINGS)

WEB_DIRECTORY = "./web"
