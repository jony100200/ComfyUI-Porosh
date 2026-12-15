# Advanced super-resolution (experimental)

Use Super Resolution Plan and Image Super Resolution for ordinary 2x refinement. Advanced options are separate:

- Super Resolution Tiles requires a compatible loaded Kandinsky ImageSR handle with native tile controls. Choose tile size, overlap, tile batch and creativity. The node reports geometry and pipeline time. Its memory reservation is an estimate, not a guarantee.
- Multi-Region SR Plan prepares bounded separate native-resolution crops from a reviewed mask. Connect a compatible 2x upscaler, then Multi-Region SR Merge with matching candidates and the plan. Review feathering, strength and max-delta. Empty or zero-strength plans can skip the lazy candidate branch. A region-area ratio is not a time or VRAM measurement.

These routes have controlled tests but require real-backend and representative output qualification. Inspect seams, detail and identity before accepting.
