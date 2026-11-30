# Workflows you can use

Choose a JSON file, open it in ComfyUI, select your own media and inspect the output.

| Workflow | What you get | Requirements |
| --- | --- | --- |
| [Sharpen a video without AI](01_Sharpen_Video_Without_AI_24fps.json) | A short 24 fps source; adjustable sharpening. Connect source audio to the video output. | VideoHelperSuite |
| [Analyze video and prepare shot prompts](02_Analyze_Video_and_Prepare_Shot_Prompts.json) | Inspect the first ~8 seconds. Deterministic mode gives evidence; Hybrid or AI only with a local vision model proposes descriptions. | VideoHelperSuite, PreviewAny |
| [Analyze an image and prepare a prompt](03_Analyze_Image_and_Prepare_Prompt.json) | Inspect a still reference and optionally ask a local vision model for a prompt. Image enhancement is off by default. | PreviewAny |
| [Select and preview a video region](04_Select_and_Preview_Video_Region.json) | Preview a fixed crop of the first 39 frames. Silent preview, not a tracker or final render. | VideoHelperSuite |

For longer videos and original audio stream copying, see [Export Video](../tools/README.md).
