# Tracked region refinement

For short, single-shot RGB video clips, select a region on the first frame using a mask. Track Region (CPU) propagates it using sparse optical flow and robust similarity fitting. Low confidence, appearance mismatch or a possible cut stops propagation and produces empty masks until reseeded.

Connect tracked masks to Video Character Crop (tracked/adaptive mode), or to Region Quality Plan for advisory size and local-detail checks. The latter returns a proposed weighted mask and report; extremely small or missing regions are held for review. It does not assess semantic correctness or identity.

Process the crop with a suitable external enhancement or restoration workflow, then connect the matching candidate and region context to Video Character Stitch. Keep frame count and crop geometry unchanged. Use temporal repair and the reviewed repair gate before accepting a result.

Tracking is approximate, not semantic segmentation. It can drift or fail with nonrigid motion, strong occlusion, cuts or rapid scale changes. Use reliable external masks for difficult shots. Review all candidate repairs. No new model weights or network access are required for these two nodes. The output mask budget is 256 MiB; split long or high-resolution clips.

Tests: `python -B -m unittest discover -s tests -p test_region_tracking.py -v`
