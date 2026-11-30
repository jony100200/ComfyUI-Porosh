# Export video without loading another model

This is an **optional command-line utility**, not a ComfyUI node. Use it when a finished clip needs delivery dimensions, conventional sharpening, or original audio restored. It streams frames through FFmpeg rather than loading an entire clip into a ComfyUI image batch.

```bash
python tools/export_video.py input.mp4 output.mp4 --width 1920 --height 1080 --sharp 0
```

To restore the original audio after enhancement:

```bash
python tools/export_video.py enhanced.mp4 delivered.mp4 --audio-source original.mp4 --sharp 0
```

Install FFmpeg and ffprobe first. Output must be a new file, in an existing folder on a filesystem supporting hard links. The accompanying JSON records source/output hashes, dimensions, frames and copied audio payload checks. For ordinary in-graph saving, use your normal ComfyUI video saver. This helper is not required to use Porosh. The old ks_video_enhance.py entry point remains for compatibility.
