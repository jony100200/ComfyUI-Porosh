# Porosh Region Crop (OpenVINO / Manual)

**Select an image region for repair.**

## How to use
Connect a single image. Use manual mode, center_x/center_y and width_fraction/height_fraction to select the target. Adjust context_factor and working_size. Optional OpenVINO face mode requires detector assets.

## What you get
Send crop to your existing image model and context to Selective Stitch.

## Requirements and limits
Manual mode needs no model.

Node ID: `KSRegionCrop`. [Algorithm references](../NODE_ACKNOWLEDGMENTS.md).
