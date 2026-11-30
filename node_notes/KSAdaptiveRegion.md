# Porosh Adaptive Region (Size Fade)

**Adjust repair strength as a subject changes size.**

## How to use
Connect frames and mask. Set full_below_px below zero_above_px; smoothing controls variation across frames.

## What you get
Use weighted_mask as the repair mask and inspect report.

## Requirements and limits
Uses mask size as a heuristic, not actual distance or defect detection.

Node ID: `KSAdaptiveRegion`. [Algorithm references](../NODE_ACKNOWLEDGMENTS.md).
