# Porosh v0.1.0 RC3 — Rupokar integration, faster finishing and modular layout

A faster, cleaner release bringing local Rupokar image/video nodes, accelerated CPU video finishing, Photo Studio and Alpha Studio updates, and a tidy folder layout — with all existing node IDs and workflows preserved.

## What's achieved in RC3

- **Rupokar bridge nodes (`Rupokar/`):** Generate images (`txt2img`, `img2img`, `edit`) and talking video with synchronized audio through a local Rupokar server (`127.0.0.1`) — zero diffusion weights loaded in ComfyUI. Supports dual-LoRA stacking and fast 2-step `beta57_2step` sampling.
- **Faster Natural Video Finish (`VideoFinish/`):** Exact 256-entry lookup table and OpenCV SIMD grade pipeline delivering **1.64× faster end-to-end 720p finishing** (**5.36× faster** frame kernel, bit-exact output) plus lazy imports for **7.16× faster cold import** without eagerly loading Torch.
- **Photo Studio & Alpha Studio (`PhotoStudio/`, `AlphaStudio/`):** Non-destructive layer projects, curves, colour balance, LUTs, OpenRaster (`.ora`) export, clone/healing brushes, edge contamination cleanup, temporal opacity stabilization, and repeatable folder batch recipes.
- **Production workflows (`workflows/`):** Local OpenAI-compatible short film writer (`12`), director shot review (`13`), exact planar text/logo replacement (`14`), PRX video alpha workflow (`15`), and Rupokar single-shot workflow (`16`).
- **Cleaner native extension (`native/`):** Buffered HTTP header reads in `rupokar_http` and streamlined branchless `h3_mask_reduce` in `porosh_native`.
- **Clean modular layout:** Reorganized 59 root Python modules into 10 clear packages (`PhotoStudio`, `AlphaStudio`, `PortraitFinish`, `SuperResolution`, `VideoFinish`, `VideoRemix`, `PromptAndDirector`, `ReferenceLibrary`, `Encoders`, `core`) alongside `Rupokar`, `KSMotionCheck`, `KSRegionalDetail`, and `KSVideoDetail`. Root now holds only `__init__.py`; **all 62 node IDs remain unchanged**.
- **User-first documentation:** Streamlined guides, centralized credits in [NODE_ACKNOWLEDGMENTS.md](NODE_ACKNOWLEDGMENTS.md), public `CODE_OF_CONDUCT.md` and `CONTRIBUTING.md`, and fixed catalog links.

## Roadmap updates

- **Moved to Available:** Rupokar image/video bridge, Natural Video Finish acceleration, Photo Studio layer/filter/batch tools, Alpha Studio edge/temporal tools, local film writer, and modular package structure.
- **Planned next:** Simpler unified Photo Studio document/layer controls, expanded multi-shot reference reuse across scenes, and broader CPU / Intel Arc / NVIDIA encoder guides.

## How to update

```bash
cd ComfyUI/custom_nodes/ComfyUI-Porosh
git pull --ff-only
```

Restart ComfyUI afterward. To build or update the optional native extension for your platform, compile `native/` with Cargo/Maturin.

## Links

[README](README.md) · [Workflows](workflows/README.md) · [Node guide](node_notes/README.md) · [Roadmap](ROADMAP.md) · [Acknowledgments](NODE_ACKNOWLEDGMENTS.md)
