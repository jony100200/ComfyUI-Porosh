# Porosh workflows

Choose a starter, open its JSON in ComfyUI and select your own media.

| Workflow | Purpose | Requirements |
| --- | --- | --- |
| [Video Detail](01_Video_Detail_24fps.json) | 24 fps clip enhancement; optional sharpening | VideoHelperSuite |
| [Video Understanding](02_Video_Understanding.json) | Sample the first ~8 seconds; shot evidence and prompt proposals | VideoHelperSuite, PreviewAny |
| [Image Reference Review](03_Image_Reference_Review.json) | Still-image prompt/evidence review; enhancement off by default | PreviewAny |
| [Manual Region Preview](04_Manual_Region_Preview.json) | First 39 frames; manual crop and silent preview | VideoHelperSuite |

Start with short clips. For longer video, use a suitable streaming workflow. For configuration and delivery, see the [usage guide](../docs/USAGE.md).
