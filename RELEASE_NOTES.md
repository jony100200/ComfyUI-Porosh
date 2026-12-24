# Porosh Release Notes — v0.1.0-rc3

A faster, cleaner release with Rupokar integration, CPU video finishing, Photo Studio upgrades, and streamlined documentation.

## What's new

- **Rupokar bridge nodes:** Generate images (`txt2img`, `img2img`, `edit`) and talking video with audio through a local Rupokar server (`127.0.0.1`) — zero diffusion weights loaded in ComfyUI. Includes dual-LoRA stacking and 2-step `beta57_2step` support.
- **Faster Natural Video Finish (CPU):** Exact lookup-table and OpenCV SIMD grade path delivering **1.64× faster end-to-end 720p processing** (identical output) plus lazy optional imports for faster startup.
- **Photo Studio & Alpha Studio:** Non-destructive layer projects, curves, colour balance, LUTs, OpenRaster export, clone/healing brushes, edge cleanup, and temporal opacity stabilization.
- **Production workflows:** Local OpenAI-compatible short film writer, director shot review, exact planar text/logo replacement, PRX video alpha workflow, and Rupokar single-shot workflow.
- **Cleaner native core:** Buffered HTTP header reads in `rupokar_http` and streamlined `h3_mask_reduce`.
- **Cleaner repository:** User-focused docs, centralized credits in [NODE_ACKNOWLEDGMENTS.md](NODE_ACKNOWLEDGMENTS.md), and fixed catalog guide links.

## How to update

```bash
cd ComfyUI/custom_nodes/ComfyUI-Porosh
git pull --ff-only
```

Restart ComfyUI afterward. To build or update the optional native extension, compile `native/` with Cargo/Maturin for your platform (`porosh_native`).

## Links

[README](README.md) · [Workflows](workflows/README.md) · [Node guide](node_notes/README.md) · [Roadmap](ROADMAP.md) · [Acknowledgments](NODE_ACKNOWLEDGMENTS.md)
