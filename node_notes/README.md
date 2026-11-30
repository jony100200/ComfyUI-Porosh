# Porosh node guide

18 everyday and specialist tools, plus one legacy compatibility node. Choose a task, then open its instructions.

## Prepare
| Node | What it does | Code |
| --- | --- | --- |
| [Porosh Prompt Prepare](KSPromptPrepare.md) | Format your prompt | [Source](../preparation.py) |
| [Porosh Reference Folder](KSReferenceFolder.md) | Load a reference and its prompt | [Source](../preparation.py) |
| [Porosh Resolution & Duration](KSResolutionPlan.md) | Plan image size, video length and memory | [Source](../preparation.py) |
| [Porosh Prompt & Understanding](KSPromptUnderstanding.md) | Understand a reference and propose a prompt | [Source](../understanding.py) |

## Regions
| Node | What it does | Code |
| --- | --- | --- |
| [Porosh Region Crop (OpenVINO / Manual)](KSRegionCrop.md) | Select an image region for repair | [Source](../KSRegionalDetail/image_regions.py) |
| [Porosh Selective Stitch (Lazy Refinement)](KSSelectiveStitch.md) | Apply an image repair only when needed | [Source](../KSRegionalDetail/image_regions.py) |
| [Porosh Video Manual Region](KSVideoManualRegion.md) | Make a rectangular video mask | [Source](../KSVideoDetail/video_regions.py) |
| [Porosh Video Character Crop](KSVideoCharacterCrop.md) | Crop a subject from a video | [Source](../KSVideoDetail/video_regions.py) |
| [Porosh Video Character Stitch](KSVideoCharacterStitch.md) | Blend a processed subject back into video | [Source](../KSVideoDetail/video_regions.py) |

## Enhance
| Node | What it does | Code |
| --- | --- | --- |
| [Porosh Deterministic Enhance (CPU)](KSDeterministicEnhance.md) | Sharpen or resize without another model | [Source](../KSMotionCheck/regional.py) |
| [Porosh Adaptive Region (Size Fade)](KSAdaptiveRegion.md) | Adjust repair strength as a subject changes size | [Source](../KSMotionCheck/regional.py) |
| [Porosh Temporal Repair Blend (CPU)](KSTemporalRepairBlend.md) | Reduce variation in a masked repair over time | [Source](../KSMotionCheck/temporal.py) |

## Review
| Node | What it does | Code |
| --- | --- | --- |
| [Porosh Motion Inspector (CPU, no model)](KSMotionInspector.md) | Find candidate motion problems | [Source](../KSMotionCheck/motion_nodes.py) |
| [Porosh Reviewed Repair Gate (Lazy)](KSReviewedRepairGate.md) | Skip or approve a repair branch | [Source](../KSMotionCheck/regional.py) |
| [Porosh Candidate Quality Gate](KSCandidateGate.md) | Choose between an original and a repaired image | [Source](../KSRegionalDetail/image_regions.py) |

## Specialist
| Node | What it does | Code |
| --- | --- | --- |
| [Porosh Pose Region Crop (OpenVINO MoveNet)](KSPoseCrop.md) | Locate an image body region | [Source](../KSRegionalDetail/image_regions.py) |
| [Porosh Character Reference Comparison (OpenVINO)](KSCharacterReferenceCompare.md) | Compare character reference similarity | [Source](../KSRegionalDetail/image_regions.py) |
| [Porosh Hand Landmark Inspection (OpenVINO)](KSHandLandmarks.md) | Inspect hand landmarks | [Source](../KSRegionalDetail/image_regions.py) |

## Compatibility
| Node | What it does | Code |
| --- | --- | --- |
| [Porosh Region Stitch (CPU)](KSRegionStitch.md) | Blend a repaired region (legacy) | [Source](../KSRegionalDetail/image_regions.py) |
