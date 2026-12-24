# Advanced Super-Resolution (experimental)

For standard 2× refinement, use **Super Resolution Plan** and **Image Super Resolution**. Separate advanced nodes are available for specialized workflows:

- **Super Resolution Tiles:** Drives a compatible loaded Kandinsky ImageSR handle with explicit tile size, overlap, tile batch, and creativity controls. Reports geometry and pipeline timing; memory estimates are advisory.
- **Multi-Region SR Plan / Merge:** Splits a reviewed mask into bounded native-resolution crops for a connected 2× upscaler, then merges candidates with feathering, strength, and `max_delta` limits. Empty or zero-strength plans skip the lazy candidate branch.

Inspect seams, detail, and identity before accepting results.
