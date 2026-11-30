# Starter workflows
Open the JSON in ComfyUI, select your own source, and inspect the result before production use. These examples are intentionally small and contain no private media or model weights.
| File | Purpose | Requirements |
| --- | --- | --- |
| [01_Video_Detail_24fps.json](01_Video_Detail_24fps.json) | 24 fps clip enhancement; optional sharpening | VideoHelperSuite |
| [02_Video_Understanding.json](02_Video_Understanding.json) | Sample first ~8 s, shot evidence, prompt proposals | VHS, PreviewAny |
| [03_Image_Reference_Review.json](03_Image_Reference_Review.json) | Still image prompt/evidence review, enhancement off by default | PreviewAny |
| [04_Manual_Region_Preview.json](04_Manual_Region_Preview.json) | First 39 frames, manual crop; silent preview | VHS |
For longer material use a suitable streaming workflow. Actual browser/runtime checks are pending. The older experimental model-specific graphs remain private until individually qualified and sanitized.
