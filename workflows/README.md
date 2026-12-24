# Porosh Workflows

Open any JSON file in ComfyUI, select your own media, and follow the numbered groups.

| Workflow | What it does | Requirements |
| --- | --- | --- |
| [01 — Sharpen video without AI](01_Sharpen_Video_Without_AI_24fps.json) | Adjustable CPU detail enhancement for a short 24 fps clip | VideoHelperSuite |
| [02 — Analyze video and prepare shot prompts](02_Analyze_Video_and_Prepare_Shot_Prompts.json) | Shot evidence and optional local AI prompt proposals | VideoHelperSuite, PreviewAny; optional local vision endpoint |
| [03 — Analyze an image and prepare a prompt](03_Analyze_Image_and_Prepare_Prompt.json) | Image evidence and optional local AI suggestions | PreviewAny; optional local vision endpoint |
| [04 — Select and preview a video region](04_Select_and_Preview_Video_Region.json) | Fixed crop preview of a short clip (silent) | VideoHelperSuite |
| [05 — Refine only a selected image region](05_Refine_Only_a_Selected_Image_Region.json) | Refine a selected face, hand, or detail and blend back | PreviewAny |
| [06 — Refine video region and keep background](06_Refine_Video_Region_and_Keep_Background.json) | Crop, refine, and reinsert a subject with source audio | VideoHelperSuite |
| [07 — Inspect motion and reduce repair flicker](07_Inspect_Motion_and_Reduce_Repair_Flicker.json) | Motion report, temporal blend proposal, and approval switch | VideoHelperSuite, PreviewAny |
| [08 — Create H3 video with image reference and audio](08_Create_H3_Video_with_Image_Reference_and_Audio.json) | Reference-driven H3 video with optional finishing and audio | Compatible H3 checkpoints, VideoHelperSuite, PreviewAny, [KJNodes](https://github.com/kijai/ComfyUI-KJNodes) (`MiniMaxChunkFeedForward`) |
| [09 — Track, refine and review video](09_Track_Refine_and_Review_Video.json) | Track a region, refine, and review before export | VideoHelperSuite, PreviewAny |
| [12 — Write and save short film](12_Write_and_Save_Short_Film.json) | Local LLM script writer, saved plan, and scene prompt extractor | Local OpenAI-compatible LLM server |
| [13 — Director shot review](13_Director_Review_Shot_RefPacks.json) | Bind character/environment reference packs and inspect a selected shot | PreviewAny |
| [14 — Exact planar replacement](14_Exact_Video_Text_Logo_Replacement.json) | Insert exact artwork, UI, or labels using reviewed corner keys | VideoHelperSuite |
| [15 — Video alpha studio](15_Video_Alpha_Studio_PRX.json) | Optional PixelMatte matte refinement and temporal opacity smoothing | Local PixelMatte runtime and checkpoint |
| [16 — Director Rupokar single shot](16_Director_Rupokar_Single_Shot.json) | Send a selected shot and opening frame to a local Rupokar server | Local Rupokar server (`127.0.0.1`) |

## Usage Notes

- **Image region refinement (05):** Set the center and size, inspect the preview, and switch Selective Stitch to **force repair** only after reviewing the candidate.
- **Video region refinement (06):** Keep frame count and crop geometry unchanged between crop and stitch. For moving subjects, supply an aligned mask from a tracker instead of the static rectangle.
- **Flicker reduction (07):** Supply two aligned clips of equal frame count and resolution (original and processed candidate). Review the report before toggling **apply reviewed repair**.
- **H3 reference video (08):** Uses Euler, Beta schedule (`alpha=0.5`, `beta=0.7`), video/audio shifts `12` / `3`, `960×544`, `124` frames at `24 fps`, tiled VAE decode, and four-chunk feed-forward. Select your own compatible checkpoints and reference image (`<Picture 1>`). Model filenames shown in the graph are examples; no weights are bundled.
- **Short film writer (12):** Set the local OpenAI-compatible endpoint URL and exact model ID before queueing. See [docs/LOCAL_FILM_WRITER.md](../docs/LOCAL_FILM_WRITER.md).
- **Exact planar replacement (14):** Adjust corner keys (`TL, TR, BR, BL`) to match your batch length and keep batches bounded (e.g., 8 frames at 1080p).
- **Exact audio preservation:** VideoHelperSuite may re-encode audio when saving. To copy original audio packets verbatim, use [tools/export_video.py](../tools/README.md).

[Node guide](../node_notes/README.md) · [Usage guide](../docs/USAGE.md) · [Roadmap](../ROADMAP.md)
