<div align="center">

<img src="Assets/PoroshBanner.png" alt="Porosh — Supercharge your ComfyUI workflow" width="100%" />

<h1><img src="Assets/PoroshIcon.png" alt="" width="56" height="56" align="absmiddle" /> Porosh · পরশ</h1>

**A touch of refinement. Refine more. Compute less.**

Image & video production tools for ComfyUI, by Kalponic Studio.

[![Preview release](https://img.shields.io/badge/release-v0.1.0--rc2-685b91?style=flat-square&logo=github)](https://github.com/jony100200/ComfyUI-Porosh/releases)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-custom%20nodes-315c76?style=flat-square)](https://github.com/Comfy-Org/ComfyUI)
[![Python](https://img.shields.io/badge/Python-tools-3670A0?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-image%20%26%20video-258676?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![MIT](https://img.shields.io/github/license/jony100200/ComfyUI-Porosh?style=flat-square)](LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/jony100200/ComfyUI-Porosh?style=flat-square&logo=github)](https://github.com/jony100200/ComfyUI-Porosh/stargazers)

[**Get started**](#installation) · [**Workflows**](workflows/README.md) · [**Node guide**](node_notes/README.md) · [**Roadmap**](ROADMAP.md) · [**Releases**](https://github.com/jony100200/ComfyUI-Porosh/releases)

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

**59 nodes, practical workflows and development examples. No bundled model weights.**

Choose Fast, Balanced or Quality for [2× image super-resolution](docs/IMAGE_SUPER_RESOLUTION.md). Reuse your preferred AI upscaler only where it helps.

## Choose the tools for your shot

Use the [categorized node guide](node_notes/README.md) for prompt preparation, reference libraries, character refinement, selective repair, video and motion, colour and finishing, alpha and matting, super-resolution, Photo Studio, review, resources and optional encoders. The development catalog includes new experimental tools beyond the RC2 release; check the individual guide and preview limitations.

For everyday image adjustments, masks and layers, see [Photo Studio](docs/PHOTO_STUDIO.md). For reusable character and scene assets, see [Reference Library](docs/REFERENCE_LIBRARY.md).

## Native Rupokar and video production

- [Rupokar native backend](Rupokar/README.md): standalone inference with ComfyUI video/audio, continuation and preview image nodes. The 4 GiB engine milestone is separate from finishing memory requirements.
- [Film writer](docs/LOCAL_FILM_WRITER.md): local LLM screenplay and scene prompts.
- [Natural video finish](docs/NATURAL_VIDEO_FINISH.md): CPU grading and optional tracked detail.
- [Video remix](docs/VIDEO_REMIX.md): scene selection, masks and optional experimental acceleration.

## Workflows

| Start with | What it does |
| --- | --- |
| [Sharpen video without AI](workflows/01_Sharpen_Video_Without_AI_24fps.json) | Optional sharpening and 24 fps video output. |
| [Analyze video and prepare shot prompts](workflows/02_Analyze_Video_and_Prepare_Shot_Prompts.json) | Inspect sampled shots and prepare prompt proposals. |
| [Analyze an image and prepare a prompt](workflows/03_Analyze_Image_and_Prepare_Prompt.json) | Analyze a still reference and optionally enhance it. |
| [Select and preview a video region](workflows/04_Select_and_Preview_Video_Region.json) | Select and preview a subject region from a short clip. |
| [Refine only a selected image region](workflows/05_Refine_Only_a_Selected_Image_Region.json) | Refine a face, hand or detail without processing the whole image. |
| [Refine video region and keep background](workflows/06_Refine_Video_Region_and_Keep_Background.json) | Crop, refine and reinsert a selected subject. |
| [Inspect motion and reduce repair flicker](workflows/07_Inspect_Motion_and_Reduce_Repair_Flicker.json) | Review motion and stabilize an aligned candidate repair. |
| [Create H3 video with image reference and audio](workflows/08_Create_H3_Video_with_Image_Reference_and_Audio.json) | Model-specific reference-to-video recipe with optional finishing. |
| [Track, refine and review video](workflows/09_Track_Refine_and_Review_Video.json) | Track a chosen region, refine and review before export. Development example. |

Open any JSON in ComfyUI, select your media, and use the nodes you need. See the [workflow guide](workflows/README.md) for requirements.

## Installation

In your ComfyUI installation's `custom_nodes` directory:

```bash
git clone https://github.com/jony100200/ComfyUI-Porosh.git
```

Use your existing ComfyUI Python environment with Torch, NumPy, Pillow and OpenCV (`cv2`). Avoid installing multiple OpenCV variants. Restart ComfyUI and search for **Porosh**.

Video examples require [VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite); review examples use native PreviewAny. Optional specialist detectors require compatible assets and OpenVINO. Avoid loading the separate KSRegionalDetail, KSVideoDetail and KSMotionCheck packages alongside Porosh, because their node IDs overlap.

> Porosh is currently an early preview. Try it in a test installation first; hardware compatibility and live AI integrations are still being qualified.

## Find your tools faster

Open the Porosh sidebar for a compact, icon-guided overview of the available tools. It uses local Tabler SVGs, system typography and expandable touch-friendly categories. Existing workflows and native node controls remain unchanged. See [interface details](web/README.md).

## Choose how much AI to use

- **Deterministic:** measured media evidence and conventional processing, without an AI endpoint.
- **Hybrid:** measured evidence plus optional local AI assistance.
- **AI only:** send sampled frames to your chosen local OpenAI-compatible endpoint.

Use the [guide](docs/USAGE.md) to configure your endpoint and review proposals. Sampled video analysis is not continuous video or audio understanding. Regional repair uses your chosen model; it does not guarantee reconstruction of missing detail. Resource estimates are media-buffer estimates, not total model VRAM requirements.

## What is coming next?

The December 15 main-branch update includes local film writing, reusable references, native Rupokar integration, Photo Studio and video finishing. Next: broader hardware qualification, cinematic enhancement, production-ready repair and easier installation. Read [what's new](docs/NEWS.md) and [what's coming](ROADMAP.md).

## Support Porosh

If Porosh helps your workflow, [star the repository](https://github.com/jony100200/ComfyUI-Porosh) and share it with other ComfyUI creators. For questions, suggestions and reproducible issues, use [GitHub Issues](https://github.com/jony100200/ComfyUI-Porosh/issues).

[Explore every node](node_notes/README.md) · [What's next](ROADMAP.md) · [Optional video export tool](tools/README.md) · [Acknowledgments](NODE_ACKNOWLEDGMENTS.md)

[MIT](LICENSE)
