# Photo Studio

CPU-first photo editing inside ComfyUI (`Porosh / 05 Photo Studio`): adjustments, masks, non-destructive raster layers, edge cleanup, retouching, filters, LUTs, OpenRaster export, and repeatable batch recipes. No model weights are required for core editing.

## Interactive Workspace & Graph Mode

- Use **Send to Photo Studio** → edit in the sidebar → **Return to graph** → **Receive from Photo Studio**. Use **Full workspace** to expand the editor.
- Supports lossless 16-bit PNG transport and basic operations up to 8 Mi pixels; specialist operations are bounded at 4 Mi pixels.
- Graph nodes share the same CPU processing core as the sidebar, so saved recipes apply identically to single images or bounded folders.

## Capabilities

- **Adjustments & filters:** Brightness, contrast, saturation, gamma, curves, colour balance, LUT (`.cube` 2–33 grid), colour presets, and 18 shared masked effects/presets. All default to no-op and preserve alpha.
- **Masks & selections:** White = edit mask, separate foreground opacity (`white = keep`). Original pixels stay unchanged outside the active mask.
- **Retouch & repair:** Fill, clone source/brush, healing brush, portrait detail recovery, reference tone matching, and selective crop/stitch repair.
- **Non-destructive layers:** Version-2 raster-layer projects with separate opacity and adjustment masks, layer thumbnails, Move/Scale/Rotate preview transforms, draggable curves, RGB display histogram, 512 px draft previews, and unified undo/redo history.
- **Text, gradients & effects:** Add text or gradient layers with outline and shadow controls, previewed through ComfyUI's native compositor.
- **OpenRaster & batches:** Export layered `.ora` files (bakes adjustments, effects, and transforms at 8-bit precision; import supports flat stacks). Apply saved recipes sequentially to folders without overwriting originals.
- **Optional cutout & matting:** Lightweight CPU cutout (when a compatible ONNX runtime is configured), edge inspection/cleanup, and optional PixelMatte / AlphaAnything wrappers (see [Alpha Studio](ALPHA_STUDIO.md)).

## Requirements & Limits

- Uses ComfyUI's native layer compositor (`AddLayer`, `ImageCompositor`, `LayersFromBoundingBoxes`) where available; standard `IMAGE`/`MASK` graph nodes work independently.
- Optional models are loaded lazily on demand with explicit device selection and never downloaded automatically.
- No automatic alpha erosion, hidden disk writes, or background GPU polling.
