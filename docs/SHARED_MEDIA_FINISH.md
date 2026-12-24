# Shared Image and Video Finishing

The portrait detail and tone-matching nodes accept either a single image or a bounded frame batch. Select a region manually or supply an aligned tracked mask to restore real detail from a matching donor frame or apply conservative tone correction and retouching.

- Empty or lost masks leave the original frame unchanged.
- No donor repetition, auto-alignment, or generated microtexture on video clips.
- Output RGB, RGBA, and opacity share a CPU `float32` buffer with unchanged geometry and frame count.
- Keep video segments within the 768 MiB output budget.

## Recommended Workflow

1. Inspect the source clip and select or track the target region.
2. Apply CPU detail restoration or tone matching first when correcting lost texture or colour.
3. For missing or distorted geometry, crop and repair with an external reference-guided model, then stitch back aligned frames.
4. Optionally enable temporal checks in **Video Repair Review** to compare repair residuals against motion-compensated previous frames. Review all frames before approving.
5. Export at source timing with source audio preserved.
