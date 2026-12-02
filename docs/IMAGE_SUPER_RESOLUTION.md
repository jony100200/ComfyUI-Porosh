# Image super-resolution

Porosh now supplies two composable nodes in **Porosh / 02 Enhance**.

- **Super Resolution Plan**: supplies the native-resolution image or context crop to a connected image upscaler. Choose Fast (no AI work), Balanced (a reviewed mask and context margin), or Quality (entire image).
- **Image Super Resolution**: returns a 2x image, applied mask and report. Connect the plan output and the backend's 2x IMAGE output to its lazy candidate input.

```text
Load Image --> Super Resolution Plan --> compatible 2x upscaler --> candidate
                         |                                       |
                         +---------------- plan -----------------+
                                        Image Super Resolution --> Save Image
```

For Kandinsky ImageSR 2.0 choose x2, initially low creativity. Other upscalers that return precisely twice the planned input dimensions work through the same IMAGE connection. No bundled weights, downloading, backend-specific loader or duplicated tile implementation.

Fast uses the existing deterministic enhancement; an empty mask or zero strength also avoids requesting the lazy AI branch. Balanced requires an explicit mask, uses the bounding rectangle plus context without resizing the model input, limits its area, and feathers inward. The composite is exactly unchanged outside the applied mask compared with Fast. The max-delta control bounds Balanced's pixel changes; Quality at full strength returns the complete backend output unchanged. Quality at lower strength blends with the conventional result. This is not an identity or semantic accuracy guarantee.

One RGB still at a time, input at most 4,194,304 pixels, exact 2x candidate geometry. Regional processing is limited to a single bounding rectangle in this initial version; widely separated regions may exceed the area cap. Backend tile alignment, batching, overlap, compilation, memory and quantized kernels remain backend responsibilities. The area ratio is not a runtime or VRAM estimate. Do not attach separate output nodes to the AI branch when benchmarking Fast, because they independently request execution.

Tests cover lazy selection, exact full-image candidate, mask boundary fidelity, bounded change, crop geometry, missing/invalid candidates and masks. Fast, Balanced and Quality have been exercised in a live ComfyUI installation on Intel Arc Pro B60. In one 1024×1024 to 2048×2048 test, Fast took 1.106 s, warm Balanced with a 384×384 context crop took 2.318 s, and warm Quality took 14.981 s. These are single observations, not universal performance promises. Balanced changes only the selected mask; its output was byte-identical to Fast outside the selected region in the saved RGB images. Quality and Balanced are not detail-equivalent across the whole image.
