# Installation notes

Install Porosh in ComfyUI's custom_nodes directory and restart. Search for Porosh in the node menu.

- Use the existing ComfyUI Torch, NumPy, Pillow and OpenCV environment.
- Video examples use VideoHelperSuite. Review examples use native PreviewAny.
- Optional specialist detectors need compatible detector assets and OpenVINO.
- Avoid loading the standalone KSRegionalDetail, KSVideoDetail and KSMotionCheck packages together with Porosh; their node IDs overlap.

See [the usage guide](docs/USAGE.md) for details. This is an early preview; try it in a separate test installation.
