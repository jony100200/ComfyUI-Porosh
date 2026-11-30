<div align="center">

# Porosh · পরশ

**A touch of refinement.**

Image & video production tools for ComfyUI, by Kalponic Studio.

[![Preview release](https://img.shields.io/badge/release-v0.1.0--rc1-685b91?style=flat-square&logo=github)](https://github.com/jony100200/ComfyUI-Porosh/releases)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-custom%20nodes-315c76?style=flat-square)](https://github.com/Comfy-Org/ComfyUI)
[![Python](https://img.shields.io/badge/Python-tools-3670A0?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-image%20%26%20video-258676?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![GitHub stars](https://img.shields.io/github/stars/jony100200/ComfyUI-Porosh?style=flat-square&logo=github)](https://github.com/jony100200/ComfyUI-Porosh/stargazers)

[**Get started**](#installation) · [**Workflows**](workflows/README.md) · [**Node guide**](docs/USAGE.md) · [**Releases**](https://github.com/jony100200/ComfyUI-Porosh/releases)

</div>

## Create. Refine. Deliver.

Good generation is only the beginning. Porosh brings prompt preparation, media understanding, selective repair and finishing tools into one ComfyUI toolkit. Improve an existing shot without rebuilding the whole workflow, use local AI when you need it, and keep simple operations model-free.

| Capability | What you can do |
| --- | --- |
| **Prompt & media understanding** | Prepare prompts, inspect images and sampled video, propose shot descriptions and review corrections. |
| **Reference management** | Load reference images and text sidecars; label independent image references by role. |
| **Selective refinement** | Crop a region, process it with your preferred model, and blend it back into the original. |
| **Motion & consistency** | Inspect motion, select keyframes and optionally blend repair residuals across frames. |
| **Model-free enhancement** | Resize and refine detail with conventional image processing, without loading another model. |
| **Resource planning** | Plan dimensions, duration and dense media-buffer sizes before processing. |
| **Delivery** | Export video with source-audio preservation and an optional verification receipt. |

**19 nodes. Four starter workflows. No bundled model weights.**

## Workflows

| Start with | What it does |
| --- | --- |
| [Video Detail](workflows/01_Video_Detail_24fps.json) | Optional sharpening and 24 fps video output. |
| [Video Understanding](workflows/02_Video_Understanding.json) | Inspect sampled shots and prepare prompt proposals. |
| [Image Reference Review](workflows/03_Image_Reference_Review.json) | Analyze a still reference and optionally enhance it. |
| [Manual Region Preview](workflows/04_Manual_Region_Preview.json) | Select and preview a subject region from a short clip. |

Open any JSON in ComfyUI, select your media, and use the nodes you need. See the [workflow guide](workflows/README.md) for requirements.

## Installation

In your ComfyUI installation's `custom_nodes` directory:

```bash
git clone https://github.com/jony100200/ComfyUI-Porosh.git
```

Use your existing ComfyUI Python environment with Torch, NumPy, Pillow and OpenCV (`cv2`). Avoid installing multiple OpenCV variants. Restart ComfyUI and search for **Porosh**.

Video examples require [VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite); review examples use native PreviewAny. Optional specialist detectors require compatible assets and OpenVINO. Avoid loading the separate KSRegionalDetail, KSVideoDetail and KSMotionCheck packages alongside Porosh, because their node IDs overlap.

> Porosh is currently an early preview. Try it in a test installation first; hardware compatibility and live AI integrations are still being qualified.

## Choose how much AI to use

- **Deterministic:** measured media evidence and conventional processing, without an AI endpoint.
- **Hybrid:** measured evidence plus optional local AI assistance.
- **AI only:** send sampled frames to your chosen local OpenAI-compatible endpoint.

Use the [guide](docs/USAGE.md) to configure your endpoint and review proposals. Sampled video analysis is not continuous video or audio understanding. Regional repair uses your chosen model; it does not guarantee reconstruction of missing detail. Resource estimates are media-buffer estimates, not total model VRAM requirements.

## Support Porosh

If Porosh helps your workflow, [star the repository](https://github.com/jony100200/ComfyUI-Porosh) and share it with other ComfyUI creators. For questions, suggestions and reproducible issues, use [GitHub Issues](https://github.com/jony100200/ComfyUI-Porosh/issues).

[Individual node notes](node_notes/) · [Acknowledgments](NODE_ACKNOWLEDGMENTS.md)
