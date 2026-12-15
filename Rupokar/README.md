# Porosh / Rupokar — native backend preview

[Rupokar Engine](https://github.com/jony100200/Rupokar-Engine/releases/tag/v0.1.0) runs supported image and audiovisual video inference independently of ComfyUI. Porosh sends requests over loopback using its Rust/PyO3 extension. No separate graphical interface or duplicate diffusion weights are required by these nodes.

## Setup

1. Install and configure Rupokar using its release instructions. Start its local job server. The public default is http://127.0.0.1:1234. If that port is busy, choose a free port and set the same URL in Porosh (or set RUPOKAR_SERVER_URL before starting ComfyUI).
2. Install the native extension into **ComfyUI's own Python environment** (Python 3.10+). From the Porosh repository, with a Rust toolchain and maturin installed:

```bash
maturin build --release -m native/Cargo.toml -o dist
python -m pip install dist/porosh_native-*.whl
```

On Windows, select the actual wheel filename and the Python executable used by ComfyUI. FFmpeg and ffprobe must be available on PATH for video workflows. Restart ComfyUI.
3. Search for Porosh/Rupokar. Select a model recipe with its files installed on the Rupokar server. If catalog discovery fails, check the server URL and model roots; cached recipe names are not proof that a model is ready.

## Nodes

- **Rupokar Video + Audio:** sends a video generation job to the server and returns frames, stereo audio and an MP4 path. T2V is end-to-end qualified; use I2V/FLF2V only with a supporting recipe.
- **Rupokar Last Frame:** extracts the last frame for continuation.
- **Rupokar Image Generate (preview):** sends a text-to-image job to the server. Enter an installed image recipe ID. This node has not yet completed a live generation qualification.
- See [starter video workflow](../workflows/09_Rupokar_Video_Audio.json). Requires VideoHelperSuite. Optional upscalers are separate from the engine.

## Verified baseline and limitations

The released 4 GiB video inference budget is an achieved milestone on Intel Arc Pro B60. The tested Porosh bridge generated 512x288, 124 frames, 24 fps, 5.17 seconds with native audio. It reproduced the prior engine output byte-for-byte. The local ComfyUI execution took 199.66 seconds. This does not qualify every physical 4 GB GPU or the memory budget of the entire enhancement pipeline. Native NVIDIA audiovisual support is not qualified in v0.1.0.

Transport is IPv4 loopback only, with a 64 MiB JSON body limit. Large outputs and nonlocal endpoints are not qualified. Catalog fallback, missing models, additional image recipes, and other hardware need further testing. The extension is optional for unrelated Porosh nodes; it must be installed for Rupokar calls.

Use your existing finishing tools, including video super-resolution, after inference. Preserve source audio by stream copy when exact audio is required.
