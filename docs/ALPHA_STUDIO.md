# Alpha Studio

Transparency and edge-refinement nodes under `Porosh / 05 Photo Studio` and `Porosh / 06 Alpha and Matting`. See [Photo Studio](PHOTO_STUDIO.md) for broader image editing tools.

## Nodes

- **Alpha Extract:** Takes RGB plus a target prompt using an optional local AlphaAnything image-to-RGBA adapter. Generative extraction may alter appearance, geometry, or resolution.
- **Alpha Refine & Inspect:** Takes aligned RGB and foreground opacity (`white = keep`). Run **Detect only** first. Colour cleanup reduces local edge contamination conservatively without eroding alpha.
- **PixelMatte / Video Matte:** Takes an aligned source image (or bounded video batch) and rough foreground opacity mask. Derives a trimap automatically; requires a reliable rough mask.
- **Temporal Opacity:** Aligns the previous raw mask to the current frame to smooth uncertain edge opacity on a single tracked subject while preserving RGB and definite foreground/background. Process up to 16 Mi pixels per batch with one overlapping frame at batch boundaries.

## Setup

External matting adapters are optional and require locally installed `AlphaAnything` or `PixelMatte` packages and checkpoints. No dependencies or weights are downloaded automatically. ComfyUI `Load Image` outputs inverse opacity as its mask — invert it before passing it to these nodes.

## Limits

- Still images and temporal frames are limited to 4,194,304 pixels per frame.
- PixelMatte working side defaults to 1024; full-resolution refinement requires additional memory.
- No automatic alpha erosion, disk writes, or background polling.
