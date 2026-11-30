# Porosh Temporal Repair Blend (CPU)

**Reduce variation in a masked repair over time.**

## How to use
Connect original and matching candidate frames and mask. Start history_strength at 0.25; preview motion and scene changes. Use an unweighted candidate when possible to avoid applying mask strength twice.

## What you get
Use returned IMAGE for review and export.

## Requirements and limits
CPU optical flow; fast motion/occlusion can still fail. Not frame interpolation.

Node ID: `KSTemporalRepairBlend`. [Algorithm references](../NODE_ACKNOWLEDGMENTS.md).
