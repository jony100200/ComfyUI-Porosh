# Shared image and video finishing

The same portrait and tone tools now accept one image or a bounded frame batch. Select a region manually or use a reliable tracked mask. Restore real detail from one matching aligned donor per frame, or use conservative tone correction and retouching. No donor repetition, auto-alignment or generated microtexture on clips. Lost/empty masks preserve the original frame. Output RGB, RGBA and opacity share a CPU float32 buffer; the frame count and geometry do not change. Use short segments within the 768 MiB output budget and review before export.

## Recommended workflow
1. Inspect the original clip; track/select the damaged area.
2. Crop if an external repair model is needed. Use deterministic portrait finish or tone match first when the problem is lost detail or colour.
3. For genuinely missing or distorted facial geometry, select an external reference-guided repair model, then stitch the matching frames back into the original. The CPU detail path cannot reconstruct geometry.
4. Optionally enable temporal checking in Video Repair Review. It compares the current repair residual against the previous residual warped using motion in the original footage. A large change on reliable support rejects the candidate. Unreliable correspondence or edit start/stop is explicitly reported as unverified, not a proof of stability. Review all frames before approving; default retains the original.
5. Export at source timing with source audio; verify delivery.

## Qualification (2026-12-02)
85 regression tests passed. Existing SelfLift presenter clip, first 12 frames resized to 512x288; central test rectangle, not detected face. Synthetic blur within the selected region; aligned original as donor. CPU restoration 0.306 s for 12 frames on two threads; full-frame mean absolute error fell from 0.00475250 to 0.00175643, 63.0% lower. Outside-mask pixels exact. On the same source, stable injected residual passed and alternating residual failed; all 11 frame pairs had sufficient support. This is a controlled test of detail recovery and flicker detection, not a visual identity/anatomy benchmark or complete production shot qualification.

