# Porosh workflows

Choose what you want to create. Download the JSON, open it in ComfyUI, select your own media, and follow the numbered groups.

| Workflow | What you get | Requirements |
| --- | --- | --- |
| [01 — Sharpen video without AI](01_Sharpen_Video_Without_AI_24fps.json) | Adjustable detail enhancement for a short 24 fps clip | VideoHelperSuite |
| [02 — Analyze video and prepare shot prompts](02_Analyze_Video_and_Prepare_Shot_Prompts.json) | Shot evidence and optional local AI prompt proposals from the first ~8 seconds | VideoHelperSuite, PreviewAny; local vision endpoint for AI |
| [03 — Analyze an image and prepare a prompt](03_Analyze_Image_and_Prepare_Prompt.json) | Image evidence and optional local AI suggestions | PreviewAny; local vision endpoint for AI |
| [04 — Select and preview a video region](04_Select_and_Preview_Video_Region.json) | A fixed crop of the first 39 frames, without audio | VideoHelperSuite |
| [05 — Refine only a selected image region](05_Refine_Only_a_Selected_Image_Region.json) | A selected face, hand or detail refined and blended into the image | PreviewAny; no extra model for the supplied sharpening branch |
| [06 — Refine video region and keep background](06_Refine_Video_Region_and_Keep_Background.json) | Crop, refine, and reinsert a subject with source audio | VideoHelperSuite |
| [07 — Inspect motion and reduce repair flicker](07_Inspect_Motion_and_Reduce_Repair_Flicker.json) | Motion report, temporal repair proposal, and an approval switch | VideoHelperSuite, PreviewAny; aligned original and candidate clips |
| [08 — Create H3 video with image reference and audio](08_Create_H3_Video_with_Image_Reference_and_Audio.json) | Reference-driven H3 clip with optional model-free finishing and generated audio | Compatible H3/TriPRISM checkpoints and native H3 nodes, VideoHelperSuite, PreviewAny, [KJNodes](https://github.com/kijai/ComfyUI-KJNodes) (`MiniMaxChunkFeedForward`) |

## Refine an image region (05)

Choose an image and set the manual region center and size. Inspect the original and enhanced crop previews. The supplied enhancement is conventional sharpening; it does not reconstruct anatomy. Replace that branch with a compatible image-editing model if you need generative repair, preserving crop alignment. Select **force repair** on Selective Stitch only after reviewing the result. The default **review only** keeps the original image.

## Refine a video region (06)

Begin with a complete, short 24 fps clip (1–2 seconds at modest resolution). Set the rectangle to enclose the subject throughout the clip. Crop, optionally replace the refinement branch with your own compatible processing workflow, then stitch back into the original. Keep the candidate's frame count and crop geometry unchanged. The output includes the original audio connection. A separate silent crop is also saved for external editing; mute that save node if you do not need it. This is a fixed mask, not a tracker. For moving subjects, connect an aligned mask from an existing tracker such as SAM3 instead of the manual region.

## Reduce repair flicker (07)

Select two complete short clips with identical frame count, resolution, timing and alignment: the original and a processed full-frame candidate. Use a candidate before applying region-mask weighting. Select the repair region, then adjust the adaptive size thresholds so the target region receives a useful weight. Inspect the motion and weight reports and the proposed temporal result. Toggle **apply reviewed repair** to accept it. The separate candidate preview evaluates the repair even while approval is off; mute that output if you want to skip the candidate branch. The temporal operation is not frame interpolation or anatomy repair.

## Create a reference-driven H3 video (08)

This model-specific preview uses a TriPRISM-style eight-step production recipe: Euler, Beta schedule (alpha 0.5, beta 0.7), shifts 12 video / 3 audio, 960 × 544, 124 frames at 24 fps. It includes a tiled VAE decode and a four-chunk feed-forward setting provided by KJNodes. Install a compatible KJNodes version for this recipe; it is not required by Porosh's model-free nodes. Choose compatible checkpoints in all four loaders, choose your own reference image and edit the prompt. The prompt uses `<Picture 1>` to refer to the reference image; use literal prompt mode for the native reference format. The displayed model filenames are examples from our production setup, not bundled downloads. Do not use these sampler settings with arbitrary H3 checkpoints. See [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) and [TriPRISM](https://huggingface.co/OliviaRossi/Minimax-H3-Sulphur3-10Erosmax-SingularityV2-TriPrism-TurboFusion) for their model-specific requirements. If the dynamic reference socket is missing in your frontend, add one image reference on the native H3 conditioning node and connect Load Image to it. The finishing amount defaults to zero; increase it only after inspecting the generated footage.

## Delivery and compatibility

These workflows are early previews. Use short clips and start in a test installation. The model-independent workflows require no additional generation weights; specialist and H3 workflows depend on your installed models. The H3 example has passed an isolated reference-to-video generation and audio export on an RTX 4060 Ti 16 GB at 448 × 256, 124 frames and eight sampling steps. The default 960 × 544 configuration, Intel execution and full visual/audio quality still require qualification. VideoHelperSuite can re-encode audio when saving; for verified encoded audio stream copying, see [Export Video](../tools/README.md). Keep original source files.

[Node guide](../node_notes/README.md) · [Usage guide](../docs/USAGE.md) · [Roadmap](../ROADMAP.md)

- **12_Write_and_Save_Short_Film.json** — local LLM text-only writer, structured screenplay, saved plan and selected scene prompt. See ../docs/LOCAL_FILM_WRITER.md. Set your endpoint and exact model ID before queueing.

## P0 production workflow candidates

| Workflow | Purpose |
| --- | --- |
| [13 — Director shot review](13_Director_Review_Shot_RefPacks.json) | Bind existing character/environment packages and inspect selected shot. |
| [14 — Exact planar replacement](14_Exact_Video_Text_Logo_Replacement.json) | Insert exact artwork, UI or labels; edit reviewed corner keys. |
| [15 — Video alpha studio](15_Video_Alpha_Studio_PRX.json) | Local PRX matte and temporal opacity; lossless PNG outputs; model inference pending. |
| [16 — Director Rupokar shot](16_Director_Rupokar_Single_Shot.json) | Selected shot and approved opening frame to native engine; actual workflow run pending. |

These graphs were contract-audited, not browser/GPU-qualified. Select input files and local model paths. Use 8-frame batches at 1080p; adjust corner keys to actual batch length. For exact audio, remux original packets separately; VHS may re-encode. See docs/PRODUCTION_P0.md.
