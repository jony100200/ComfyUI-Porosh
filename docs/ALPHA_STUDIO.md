# Alpha Studio (experimental)

Two transparency nodes under Porosh / 05 Photo Studio. See [Photo Studio](PHOTO_STUDIO.md) for broader photo editing and workflow plans.

## Workflow

- Alpha Extract: input RGB, describe the target or use the default main foreground object instruction. Uses AlphaAnything's image-to-RGBA adapter. This is generative extraction: appearance, geometry and resolution may change.
- Alpha Refine & Inspect: input aligned RGB and foreground opacity (white = keep). Use Detect only first. Colour cleanup estimates local colour discrepancy at partially transparent edges and repairs suspected contamination conservatively; it does not erode alpha. True translucent material and fine texture can differ naturally from the opaque interior; review before accepting.
- Optional PixelMatte + cleanup: use an aligned source image and rough foreground opacity. The trimap is derived automatically; the model is not an object detector. Use a reliable rough mask, not a mask from a geometrically changed generated image.
- Temporal opacity: use consecutive frames and one white-is-foreground opacity mask per frame for a single tracked subject. The node warps the previous raw mask into the current frame before smoothing uncertain opacity. It preserves RGB and definite foreground/background. `Strength` controls blending and `Threshold` limits acceptable luma mismatch after warping. Scene changes with a large mismatch disable blending for that pair. Split at known cuts or ID changes. Process up to 16 Mi pixels per batch, keeping one original frame and its raw mask at the start of each subsequent batch for context. Discard that duplicated output when joining batches. Start from the raw masks, not a previously stabilized batch.
- Output: RGB, foreground opacity, straight RGBA and JSON report. Ordinary ComfyUI nodes may require RGB and separate masks. ComfyUI Load Image's transparency mask is inverse opacity; invert it before feeding this node.

## Model setup

Reference upstream projects: https://github.com/WLuLi/AlphaAnything and https://github.com/White-YC/pixelmatte.
Use separately qualified upstream dependencies and expose their Python packages in the ComfyUI environment (e.g. configured PYTHONPATH). Do not blindly install upstream requirements into an active production environment. No dependencies or weights are downloaded by these nodes.
AlphaAnything requires local image-to-RGBA adapter and compatible local base model directories. PixelMatte requires the local variant directory with config.json and model.safetensors.
The wrappers load a pipeline on demand and release their reference afterward. These external pipelines do not yet participate in ComfyUI model-memory management. CUDA, XPU and CPU selections are experimental until tested; availability alone does not prove compatibility. Use available memory checks before starting. No large GPU inference was qualified in this sprint.

## Limits

Still-image modes accept one image at a time, up to 4,194,304 pixels. Temporal mode uses the same per-frame limit. PixelMatte's network working-side cap defaults to 1024. Its full-resolution refinement and model weights require additional memory. No hidden model fallback. Review fully opaque halos, isolated translucent structures, and motion at the edges before accepting a matte.
No automatic alpha erosion, no automatic disk writes, no background polling.
CPU tests: python -B -m unittest discover -s tests -p test_alpha.py -v
