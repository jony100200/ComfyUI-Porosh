# Porosh Video Character Stitch

**Blend a processed subject back into video.**

## How to use

Connect original frames, processed crop frames and region from Video Character Crop. Start with modest strength and feather. Keep candidate frame count and crop canvas unchanged. Fixed, tracked and adaptive crop metadata are supported.

## What you get

Use the returned IMAGE batch for preview or export.

## Requirements and limits

Changes only inside the supplied mask. Uses the corresponding source box and content rectangle for each frame. Does not interpolate frames or validate the semantic quality of a candidate. Inspect the result before delivery.

Node ID: `KSVideoCharacterStitch`.
