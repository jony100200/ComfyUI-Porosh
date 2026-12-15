# Natural Video Finish (CPU)

Use a single constant-frame-rate shot in the ComfyUI input folder. The node applies a fixed shot-wide grade and optional tracked face detail/shine suppression. Output includes a video path and a JSON receipt. Original audio packets are copied, not resynthesized. FFmpeg and ffprobe are required. Limits: 600 frames, 4 Mi pixels, bounded tracking masks.

Face tracking requires OpenCV's Haar cascade support and classifier data. On a minimal OpenCV build, the node logs and records a warning and applies grade only. Inspect the receipt and playback; face tracking coverage is not accuracy. No generated detail, face replacement, or geometry change is implied.

Verified internally on 13 local shots at 736x1280, 24 fps, and on the 512x288 Rupokar launch shot (grade-only: 0.97 s, exact audio preservation). The facial pass requires further qualification in the current Intel environment.
