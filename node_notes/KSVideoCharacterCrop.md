# Porosh Video Character Crop

**Prepare a subject region from a video shot.**

## How to use

Connect frames from one shot and a matching single or per-frame mask. Choose working long side and context. Select crop mode:

- Fixed: one union crop over the clip (default, compatible with existing workflows).
- Tracked: constant-size crop moves only when needed to contain the supplied mask.
- Adaptive: follows the mask and adapts crop scale to maintain a useful working resolution.

Preview the crops and masks before refinement. Missing detections hold crop position; they are reported for review. Split hard cuts before processing.

## What you get

Send crop to a video processing branch, and region to Video Character Stitch. Keep crop dimensions and frame count. Tracked and adaptive modes use a common square canvas and preserve per-frame source geometry.

## Requirements and limits

External subject masks required. This is mask-guided crop planning, not automatic subject identification or tracking. Crop changes can still occur with noisy masks or abrupt movement. Shorten clips when the output allocation exceeds the budget. No claim of reconstructing lost details.

Node ID: `KSVideoCharacterCrop`.
