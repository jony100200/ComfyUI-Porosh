# Roadmap

Porosh focuses on practical, model-free-first tools for refining images and videos inside ComfyUI without redundant computation.

## Available

- **Selective refinement:** Crop and refine faces, hands, or details in images and video while keeping unselected pixels intact.
- **Motion & finishing:** Motion inspection, tracked regional masks, temporal repair blending, CPU shot grading with audio stream copy, and exact planar replacement.
- **Photo Studio:** Interactive sidebar and CPU graph nodes for adjustments, masks, layers, curves, colour balance, clone/healing, LUTs, OpenRaster export, and batch recipes.
- **Alpha Studio:** Edge inspection and contamination cleanup, temporal opacity stabilization, and optional AlphaAnything / PixelMatte wrappers.
- **Super-resolution:** Fast (CPU), Balanced (regional 2×), and Quality (full 2×) composition with compatible upscalers.
- **Prompts & references:** Prompt preparation, reference folders, storyboard helpers, local OpenAI-compatible script writing, and shot selection.
- **Rupokar bridge:** Optional loopback client nodes for running image and video jobs through a local Rupokar server.

## Planned

- Simpler unified Photo Studio document and layer controls with faster previews.
- Expanded multi-shot continuity and reference reuse across scenes.
- Broader encoder-alignment and hardware tuning guides across CPU, Intel Arc, and NVIDIA setups.
- Additional example workflows and documentation.

Feature requests and reproducible issues are welcome in [GitHub Issues](https://github.com/jony100200/ComfyUI-Porosh/issues).
