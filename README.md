# Porosh (পরশ)
**A touch of refinement — image and video production toolkit for ComfyUI.**

Porosh by Kalponic Studio combines prompt preparation, media analysis, regional repair, model-free enhancement and review tools in one lightweight package. Use only the nodes your workflow needs.

> **Preview / v0.1.0 RC1.** CPU and simulated-endpoint tests passed. Live ComfyUI interface, AI endpoint quality and Intel/NVIDIA inference qualification are pending. This is not a stable production release.

## Quick start
1. In a separate ComfyUI test installation, clone this repository into custom_nodes:
   ```bash
   git clone https://github.com/jony100200/ComfyUI-Porosh.git
   ```
2. Use the existing ComfyUI Python environment. Torch, NumPy, Pillow and a working cv2 (OpenCV) are needed. Avoid installing multiple OpenCV variants. Optional OpenVINO detector assets are needed only for specialist functions.
3. Restart the **test instance**, search for **Porosh**, and open an example from [workflows](workflows/README.md). Video examples require VideoHelperSuite; review examples need native PreviewAny.
4. Select your own media. Start with deterministic mode and a short clip, then enable optional processing only when useful.

Do not load Porosh alongside the old KSRegionalDetail, KSVideoDetail or KSMotionCheck packages. Their class IDs are preserved so existing graphs remain compatible; loading both causes duplicate registration.

## What to use
| Need | Node or workflow |
| --- | --- |
| Prepare a prompt | Porosh Prompt Prepare |
| Understand an image or sampled video | Porosh Prompt & Understanding |
| Select an input image and sidecar | Porosh Reference Folder |
| Plan size, duration and dense buffer memory | Porosh Resolution & Duration |
| Correct one region | Regional crop and stitch |
| Inspect fast motion | Motion Inspector |
| Enhance without AI | Deterministic Enhance |
| Approve a repair | Reviewed Repair Gate |
| Deliver verified video/audio | tools/ks_video_enhance.py |

See [Usage guide](docs/USAGE.md), [workflows](workflows/README.md), and [individual node notes](node_notes/). [Acknowledgments](NODE_ACKNOWLEDGMENTS.md) identify the relevant upstream algorithms and optional tools.

## Boundaries
No weights are bundled. The prompt assistant supports a user-provided local OpenAI-compatible endpoint; deterministic mode does not call it. Hybrid and AI-only results are proposals, not verified semantic or audio facts. Video evidence is sampled; global image motion is not proof of camera movement. Regional tools do not guarantee anatomy repair. Memory estimates cover dense media buffers, not model VRAM. No automatic package installation, global memory patches or new inference backend.

## Validation and feedback
97 CPU/fixture/mocked-endpoint tests passed before rebranding. Four starter graphs passed static checks; the packaged node schemas are checked separately. Actual browser and hardware qualification is pending. Report the Porosh version, ComfyUI version, node ID, minimal workflow, device, and error log; remove private paths, credentials and media first.
