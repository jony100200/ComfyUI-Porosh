# What's next for Porosh

Porosh is a toolkit for making and refining images and videos in ComfyUI. Updates focus on helping you finish better work with less repeated processing.

## Available now — preview

- Refine a face, hand or other detail without replacing the whole image.
- Crop and refine a video region while keeping its background.
- Inspect motion, review repairs and reduce repair flicker.
- Sharpen or resize without loading another generation model.
- Choose fast 2× image finishing, selective detail restoration or full-image restoration with a compatible upscaler. [See the guide](docs/IMAGE_SUPER_RESOLUTION.md).
- Prepare prompts and reference images; use optional local AI to inspect media.
- Choose from [eight example workflows](workflows/README.md), including reference-driven video with audio.

## Latest main-branch improvements

- Prepare multiple prompts or reference-image jobs from one existing workflow. [See how](tools/README.md#prepare-a-folder-of-reference-jobs).
- Less temporary memory for selected video-region operations.
- Clearer prompt preparation and a documented reference-to-video example.

## Coming next

- **Reusable references:** Keep character, clothing and location references together and reuse them across scenes without unnecessary re-encoding.
- **Storyboard production:** Plan a sequence from one multi-panel image and guide individual shots with reusable references.
- **Better video repairs:** Track a moving subject, refine selected details and preserve accepted parts of the footage.
- **Easier controls:** A clearer library and sidebar, practical workflows and more before/after examples.
- **Lighter local generation:** Test compatible shared encoders and reference caching to reduce repeated work while protecting output quality.
- **Hardware guidance:** Practical settings for Intel Arc and NVIDIA, plus easier installation.

Upcoming features are not yet available as finished workflows. No promised release dates. Tell us which workflow would save you the most time in [GitHub Issues](https://github.com/jony100200/ComfyUI-Porosh/issues).
