# Using Porosh
## Prompt and references
Connect an IMAGE to Prompt & Understanding. Select Deterministic for measured evidence without a model; Hybrid for evidence plus endpoint assistance; AI only for sampled images without the deterministic scan. Paste your own local HTTP endpoint (for example http://127.0.0.1:1234/v1) and model ID if needed. The optional KS_ASSISTANT_API_KEY environment variable is read by the runtime; never put keys in a shared graph. Check the result and evidence/status before using a proposal.
For independent references, choose Reference images and enter one role label per image, in batch order. Video frames is a consecutive frame batch; set the actual batch FPS. Shot prompts are structured proposals, and Review corrections never automatically apply changes. Deterministic mode does not infer semantic descriptions from pixels.
## Region and motion
Use a manual mask or compatible external subject mask. Crop the region, process the crop with an existing model if required, then stitch with the original context. Keep frames aligned. Review the repair before accepting. Motion Inspector flags candidate problems; Temporal Repair Blend may reduce flicker but is not motion reconstruction.
## Model-free enhancement
Start with scale 1, amount 0, then raise amount gradually. Larger batches can exceed the output budget. Resolution & Duration estimates dense float32 buffers and suggests chunk limits for workflows that support chunking. Use native ComfyUI attention and memory controls when necessary; do not unload models during an active render.
## Delivery
With ffmpeg and ffprobe available, run:
```bash
python tools/export_video.py input.mp4 output.mp4 --width 1920 --height 1080 --sharp 0
```
Output must be a new path on a filesystem supporting hard links. Optionally use --audio-source original.mp4 for an enhanced clip. The JSON receipt records hashes, dimensions, duration, frame count and audio payload checks. For other container/codec combinations, the exporter may reject incompatible stream metadata. This does not prove perceptual lip sync.
## Troubleshooting
- Duplicate node names: remove old copies from the test instance, keep backups elsewhere.
- Missing cv2: check which OpenCV distribution your ComfyUI environment uses before installing another.
- Missing PreviewAny or VHS nodes: update or install the applicable dependency in the test instance.
- Endpoint failure: use deterministic mode or check the local service and chosen model. No automatic public network routing.
- Out of memory: reduce frames/resolution or use the model's native tiling and streaming delivery. Porosh does not promise to fit a model in VRAM.

## Find a specific node
Browse the [complete node guide](../node_notes/README.md) and [starter workflows](../workflows/README.md).
