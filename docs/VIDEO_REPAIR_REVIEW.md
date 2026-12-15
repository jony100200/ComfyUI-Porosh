# Review a tracked video repair

Open `workflows/09_Track_Refine_and_Review_Video.json`. The workflow uses VideoHelperSuite for video input and export.

1. Load a short single-shot clip and select the first-frame region.
2. Track Region produces per-frame masks. Inspect the tracking report and stop or reseed if tracking is lost.
3. Adaptive crop produces a consistent working canvas. The default enhancement is deterministic and does not reconstruct missing details. A compatible external restoration graph can replace it if it returns exactly the same frame count and crop geometry.
4. Stitch the candidate into the source, then inspect the output before approving Video Repair Review.
5. Approve only after visual review. The node checks all frames for changes outside the mask, unusually large changes and boundary changes. Enable Check temporal to screen repair-induced flicker along reliable motion in the source; inspect unverified pairs manually. See [Shared image and video finishing](SHARED_MEDIA_FINISH.md). A failing screen retains the original. Invalid tensor data raises an explicit error.
6. Export with source audio, ensuring the output frame rate and duration match the loaded clip.

This workflow defaults to holding the original. The integrity screen does not determine whether a face, body or hand is correct, and does not verify identity. Reference-guided model restoration remains a separately selected and qualified workflow.

Regression tests use synthetic images. Run `python -B -m unittest discover -s tests -v`.
