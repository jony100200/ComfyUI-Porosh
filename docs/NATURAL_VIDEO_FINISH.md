# Natural Video Finish

Deterministic single-shot video finishing node (`PoroshNaturalVideoFinish`, `natural_video_finish.py`).

## Scope & Usage
- Input: local video path relative to the ComfyUI input directory.
- Output: finished video under `Porosh_Video_Finish/` plus a JSON receipt (preserving original audio stream timing, frame count, and frame rate).
- Grade profiles: `neutral`, `daylight`, `warm interior`, `morning`, `night`, with independent grade and face-region strength controls.
- Processing: CPU streaming frames with a fixed per-shot luminance curve, bounded source-detail bands, facial shine suppression, and shadow lift. Uses `region_tracking._step` and `portrait_core.retouch` with frontal/profile Haar-assisted detection; lost regions are left untouched.

## Limits & Requirements
- Single subject/shot only; maximum 600 constant-frame-rate frames, 4M pixels per frame, bounded mask storage.
- Requires `ffmpeg`. Runs on CPU with no GPU models, no face replacement, no synthesized texture, no LoRA, and no VLM.
- Review outputs visually, especially across profile angles, occlusions, and false detections.
