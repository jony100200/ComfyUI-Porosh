# Porosh Deterministic Enhance (CPU)

**Sharpen, resize or recover existing detail without another model.**

## How to use
Connect images or a short frame batch. Start with scale 1 and a low amount. Scale 2 doubles both dimensions; the optional mask restricts enhancement.

Connect `aligned_donor` to transfer existing luminance detail rather than sharpen. The donor must have exactly the output geometry and one temporally corresponding frame per output frame. Use an aligned pre-enhancement version of the same shot, not an unrelated character portrait. Increase amount gradually; radius controls the detail scale, threshold removes small residuals, and max_delta limits changes.

## What you get
Preview IMAGE and save only if improvement is useful. The donor path uses a coarse appearance screen, rejecting obvious mismatches; this is not proof of correct alignment. It does not automatically align, infer identity or reconstruct absent geometry. Zero mask regions preserve the input at scale 1.

## Requirements and limits
CPU processing, no additional model weights. Donor mode is limited to 4 Mi-pixels per frame and the existing 768 MiB float32 output budget. These are allocation bounds, not total peak process memory. For long clips, process shorter intervals. Existing workflows without a donor retain conventional sharpening.

Node ID: `KSDeterministicEnhance`. [Algorithm references](../NODE_ACKNOWLEDGMENTS.md).
