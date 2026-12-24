<div align="center">

<img src="Assets/PoroshBanner.png" alt="Porosh — Refinement and Production Tools for ComfyUI" width="100%" />

<h1><img src="Assets/PoroshIcon.png" alt="" width="56" height="56" align="absmiddle" /> Porosh · পরশ</h1>

**A touch of refinement. Refine more. Compute less.**

Image & video production tools for ComfyUI, by Kalponic Studio.

[![ComfyUI](https://img.shields.io/badge/ComfyUI-custom%20nodes-315c76?style=flat-square)](https://github.com/Comfy-Org/ComfyUI)
[![Python](https://img.shields.io/badge/Python-tools-3670A0?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-image%20%26%20video-258676?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![MIT](https://img.shields.io/github/license/jony100200/ComfyUI-Porosh?style=flat-square)](LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/jony100200/ComfyUI-Porosh?style=flat-square&logo=github)](https://github.com/jony100200/ComfyUI-Porosh/stargazers)

[**Installation**](#installation) · [**Workflows**](workflows/README.md) · [**Node guide**](node_notes/README.md) · [**Roadmap**](ROADMAP.md) · [**Release notes**](RELEASE_NOTES.md) · [**Releases**](https://github.com/jony100200/ComfyUI-Porosh/releases)

</div>

## Overview

Porosh brings prompt preparation, media analysis, selective regional repair, colour finishing, alpha tools, Photo Studio, and optional Rupokar backend nodes into one ComfyUI package. Keep simple operations fast and model-free on CPU, and connect your preferred local models where generative processing is needed.

| Capability | What it provides |
| --- | --- |
| **Prompt & media analysis** | Prepare prompts, inspect images and sampled clips, propose shot descriptions, and review edits. |
| **Reference management** | Load ordered reference images and text sidecars; organize reusable character and location packs. |
| **Selective refinement** | Crop a region, run your preferred model on just that area, and stitch it back seamlessly. |
| **Motion & finishing** | Inspect motion, stabilize aligned repair residuals, grade single shots on CPU, and preserve source audio. |
| **Photo Studio & alpha** | CPU-first adjustments, masks, layers, edge cleanup, optional matting, and folder batch recipes. |
| **Super-resolution** | Choose Fast (CPU), Balanced (regional 2×), or Quality (full 2×) with compatible upscalers. |
| **Resource planning** | Plan bounded dimensions, frame counts, and dense buffer sizes before queueing heavy runs. |
| **Rupokar bridge** | Optional nodes to run image and video jobs through a local Rupokar server (`127.0.0.1`). |

No model weights are bundled or downloaded automatically.

## Workflows

| Workflow | Description |
| --- | --- |
| [01 — Sharpen video without AI](workflows/01_Sharpen_Video_Without_AI_24fps.json) | Adjustable CPU detail enhancement for a short 24 fps clip. |
| [02 — Analyze video and prepare shot prompts](workflows/02_Analyze_Video_and_Prepare_Shot_Prompts.json) | Shot evidence and optional local AI prompt proposals. |
| [03 — Analyze an image and prepare a prompt](workflows/03_Analyze_Image_and_Prepare_Prompt.json) | Inspect a still reference and prepare a prompt. |
| [04 — Select and preview a video region](workflows/04_Select_and_Preview_Video_Region.json) | Preview a cropped subject region from a short clip. |
| [05 — Refine only a selected image region](workflows/05_Refine_Only_a_Selected_Image_Region.json) | Process a face, hand, or detail without re-running the whole image. |
| [06 — Refine video region and keep background](workflows/06_Refine_Video_Region_and_Keep_Background.json) | Crop, refine, and stitch back with source audio. |
| [07 — Inspect motion and reduce repair flicker](workflows/07_Inspect_Motion_and_Reduce_Repair_Flicker.json) | Motion review, temporal blending, and approval switch. |
| [08 — Create H3 video with image reference and audio](workflows/08_Create_H3_Video_with_Image_Reference_and_Audio.json) | Reference-driven H3 video recipe with optional finishing. |
| [09 — Track, refine and review video](workflows/09_Track_Refine_and_Review_Video.json) | Track a region, refine, and review before export. |
| [12 — Write and save short film](workflows/12_Write_and_Save_Short_Film.json) | Local OpenAI-compatible LLM script writer and scene extractor. |
| [13 — Director shot review](workflows/13_Director_Review_Shot_RefPacks.json) | Select validated shots bound to reference packages. |
| [14 — Exact planar replacement](workflows/14_Exact_Video_Text_Logo_Replacement.json) | Replace flat screens, labels, or logos using reviewed corner keys. |
| [15 — Video alpha studio](workflows/15_Video_Alpha_Studio_PRX.json) | Optional PixelMatte matte refinement with temporal opacity smoothing. |
| [16 — Director Rupokar single shot](workflows/16_Director_Rupokar_Single_Shot.json) | Dispatch a selected shot to a local Rupokar server. |

See the [workflow guide](workflows/README.md) for node requirements and usage notes.

## Installation

In your ComfyUI `custom_nodes` directory:

```bash
git clone https://github.com/jony100200/ComfyUI-Porosh.git
```

Use your existing ComfyUI Python environment with Torch, NumPy, Pillow, and OpenCV (`cv2`). Avoid installing multiple OpenCV variants. Restart ComfyUI and search for **Porosh**.

Video examples require [VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite); review examples use native `PreviewAny`. Optional detectors and backends (OpenVINO, PixelMatte, AlphaAnything, Rupokar, or local LLMs) are loaded only when selected and configured.

## Sidebar & Guides

Open the Porosh sidebar for categorized access to tools, guides, and Photo Studio. See [web/README.md](web/README.md) for UI details.

- **Node guide:** [node_notes/README.md](node_notes/README.md)
- **Usage & local AI setup:** [docs/USAGE.md](docs/USAGE.md)
- **Photo Studio:** [docs/PHOTO_STUDIO.md](docs/PHOTO_STUDIO.md)
- **Alpha Studio:** [docs/ALPHA_STUDIO.md](docs/ALPHA_STUDIO.md)
- **Natural Video Finish:** [docs/NATURAL_VIDEO_FINISH.md](docs/NATURAL_VIDEO_FINISH.md)
- **Image Super-Resolution:** [docs/IMAGE_SUPER_RESOLUTION.md](docs/IMAGE_SUPER_RESOLUTION.md)
- **Reference Library:** [docs/REFERENCE_LIBRARY.md](docs/REFERENCE_LIBRARY.md)
- **Local Film Writer:** [docs/LOCAL_FILM_WRITER.md](docs/LOCAL_FILM_WRITER.md)
- **Rupokar bridge:** [Rupokar/README.md](Rupokar/README.md)
- **CLI utilities:** [tools/README.md](tools/README.md)

## Modes

- **Deterministic:** Measured evidence and conventional CPU processing, no AI endpoint required.
- **Hybrid:** Measured evidence combined with optional local OpenAI-compatible AI assistance.
- **AI only:** Send sampled frames to your configured local endpoint.

## Support

If Porosh is useful in your workflow, star the repository or report reproducible issues in [GitHub Issues](https://github.com/jony100200/ComfyUI-Porosh/issues).

[Acknowledgments](NODE_ACKNOWLEDGMENTS.md) · [MIT License](LICENSE)
