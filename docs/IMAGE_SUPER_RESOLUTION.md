# Image Super-Resolution

Composable 2× image refinement nodes under **Porosh / 02 Enhance**.

- **Super Resolution Plan:** Outputs the full image or a bounded context crop for a connected 2× upscaler.
  - **Fast:** Deterministic CPU enhancement (skips the AI branch).
  - **Balanced:** Sends only a reviewed mask bounding box plus context margin to the upscaler and composites back cleanly.
  - **Quality:** Sends the entire image to the upscaler and optionally blends with the CPU baseline.
- **Image Super Resolution:** Combines the plan and the upscaler's lazy 2× `IMAGE` output, returning the finished 2× image, applied mask, and JSON report.

```text
Load Image --> Super Resolution Plan --> compatible 2x upscaler --> candidate
                         |                                       |
                         +---------------- plan -----------------+
                                        Image Super Resolution --> Save Image
```

Any upscaler that returns exactly twice the planned input dimensions works with this interface. No weights are bundled or downloaded.

## Limits

- One RGB still per call, input up to 4,194,304 pixels, exact 2× candidate dimensions.
- Balanced processes a single bounding rectangle; widely separated masks may exceed the area cap.
- Outside the applied mask, Balanced output matches Fast byte-for-byte.
- Do not attach separate output nodes to the AI branch when using Fast mode, as they force evaluation of the lazy branch.
