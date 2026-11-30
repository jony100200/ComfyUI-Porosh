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

## Prepare a folder of reference jobs

Export a reviewed ComfyUI workflow in **API format**. Put your reference images in a folder under ComfyUI input, with optional same-name `.txt` prompt sidecars. Prepare a set of separate API jobs without loading all the images at once:

```bash
python tools/prepare_reference_batch.py --template workflow_api.json --input-root /path/to/ComfyUI/input --folder references --load-node 1 --prompt-node 2 --save-node 3 --prefix my_batch --output prepared_jobs
```

Replace the three node IDs with the native LoadImage node, the node holding the literal prompt, and the output node holding `filename_prefix`. Use `--prompt-field description` when the target is Porosh Prompt Prepare. The output folder must be new. The tool writes ordered API graphs and a manifest; it does **not** submit jobs. Run them with your existing API runner one at a time. Images without sidecars use the template prompt. This is for sequential single-reference work, not a simultaneous multi-reference conditioning pack.

## Try several prompts with one workflow

Keep your model, settings and reference inputs fixed while preparing a separate job for each prompt. Save a JSON array of prompt strings as `prompts.json`, for example:

```json
["A quiet village at dawn.\nWide establishing shot.", "A quiet village at dusk.\nWide establishing shot."]
```

```bash
python tools/prepare_reference_batch.py --template workflow_api.json --prompts prompts.json --prompt-node 2 --save-node 3 --prefix variations --output prompt_jobs
```

Use `--prompt-field description` for Porosh Prompt Prepare. Each entry becomes its own numbered API graph. Multiline prompts and repeated entries remain intact; the existing reference and sampler settings stay unchanged. Choose the seed behavior in your template before preparing jobs. The list supports up to 500 prompts, 64 KiB per prompt and 8 MiB per input file. Run the resulting jobs sequentially with your existing runner; the helper does not generate images, vary seeds automatically or submit jobs.
