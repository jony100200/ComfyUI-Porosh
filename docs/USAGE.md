# Using Porosh
## Prompt and references
Connect an IMAGE to Prompt & Understanding. Select Deterministic for measured evidence without a model; Hybrid for evidence plus endpoint assistance; AI only for sampled images without the deterministic scan. Paste your own local HTTP endpoint (for example http://127.0.0.1:1234/v1) and model ID if needed. The optional KS_ASSISTANT_API_KEY environment variable is read by the runtime; never put keys in a shared graph. Check the result and evidence/status before using a proposal.
For independent references, choose Reference images and enter one role label per image, in batch order. Video frames is a consecutive frame batch; set the actual batch FPS. Shot prompts are structured proposals, and Review corrections never automatically apply changes. Deterministic mode does not infer semantic descriptions from pixels.
## Region and motion
Use a manual mask or compatible external subject mask. Crop the region, process the crop with an existing model if required, then stitch with the original context. Keep frames aligned. Review the repair before accepting. Motion Inspector flags candidate problems; Temporal Repair Blend may reduce flicker but is not motion reconstruction.
For image or clip finishing, use Portrait Finish and Tone Match with explicit masks and matching aligned donors. Video Repair Review can optionally screen temporal changes in the repair residual. See [shared media finishing](SHARED_MEDIA_FINISH.md).
## Model-free enhancement
Start with scale 1, amount 0, then raise amount gradually. Larger batches can exceed the output budget. Resolution & Duration estimates dense float32 buffers and suggests chunk limits for workflows that support chunking. Use native ComfyUI attention and memory controls when necessary; do not unload models during an active render.
## Photo Studio (development preview)
Open the Photo Studio sidebar or find the rose-coloured Photo Studio node group in Porosh. The new Photo Recipe node and editor share a CPU recipe engine. Use the sidebar to open a photo, edit a selection, compare, undo/redo, save a snapshot project and export. The native-model selection button is experimental; it submits a normal ComfyUI job and leaves the image unchanged until Keep selected. Native layer tools operate in the graph. Use Photo Adjust for CPU brightness, contrast, saturation and gamma; its optional mask uses white = edit. Alpha Refine & Inspect accepts aligned original RGB and foreground opacity (white = keep), not ComfyUI Load Image's inverse alpha mask. Inspect first, then apply correction only when required. AlphaAnything and PixelMatte are optional experimental backends; they are not prerequisites for basic editing. Use existing Region Crop, Selective Stitch and Deterministic Enhance for repair and finishing. See [Photo Studio](PHOTO_STUDIO.md) for planned batch, mask and export improvements.
## Photo Studio graph handoff
Connect Send to Photo Studio to an image (optionally opacity and selection), queue the graph, then click Open graph photo in the Photo Studio sidebar. Full workspace opens a larger editing area. Return to graph saves an explicit transfer; use a selected Receive from Photo Studio node or paste its ID into that node. Queue when ready.

## Non-destructive layers
Open Layers and start a layer project. Add an adjustment, edit its settings, then preview. To mask a layer or its colour stack, choose Paint opacity/adjustment mask to load its source in the editor; paint the selection, then Capture the matching mask. White keeps opacity or applies adjustments respectively. Save the editable layer project; Apply composite creates a flattened photo while retaining the layer project.

## Editor interaction
Use the unified Undo/Redo for photo and layer changes. In the layer panel select a layer, preview composition, and drag on the preview using Move, Scale or Rotate. Use Preview adjustments/curves before applying full resolution. Clone source selects the source point; Clone brush selects the target stroke. Healing brush performs deterministic small-region repair. Save project includes the current photo and editable layer document.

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

## Optional native CPU finishing
Photo Recipe can use a compatible Porosh native library for checked masked RGB blending. Set the process environment variable `POROSH_NATIVE_CORE` to an absolute path to a trusted, ABI-compatible library before starting ComfyUI (`porosh_core.dll` on Windows x86-64 or `libporosh_core.so` on Linux x86-64). This is optional; if not configured or if the library/input is unsupported, the existing NumPy path remains available. No model download or compiler is required to use a supplied compatible binary. This accelerates selected CPU operations, not diffusion or GPU inference. Development qualification covers Windows and Linux direct node calls and GPU-resident inputs from Intel XPU and NVIDIA CUDA; full server/release packaging qualification is separate.
