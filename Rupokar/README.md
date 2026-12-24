# Porosh / Rupokar Integration

Connects ComfyUI to a separate `rupokar serve` backend over HTTP (`rupokar.job/1`). ComfyUI loads zero diffusion weights, so it can even run with `--cpu`.

## Nodes
- **Rupokar Image Generate (`PoroshRupokarImageGenerate`)**: `txt2img`, `img2img`, and `edit` using curated recipes (`zimage-turbo-w4a8`, `anima-q6k`, `flux2-klein-4b-q5`, `krea2-turbo-q5`, `minimax-h3-image-molmo-q5`), with `cfg_scale`, `sampler`, `negative_prompt`, and optional LoRA.
- **Rupokar Video + Audio (`PoroshRupokarVideoGenerate`)**: `t2v`, `i2v`, `flf2v`, and `ref2v` with catalog-driven recipes, dual-LoRA stacking (`lora_name`/`lora_strength` + `lora_2_name`/`lora_2_strength`), `sparse_attn` (default `5.0`), `teacache` (default `0.0`), and `beta57_2step` support.
- **Rupokar Last Frame (`PoroshRupokarLastFrame`)**: Extracts the final frame of a clip for shot-to-shot continuation.

## Local & Remote Desktop/Laptop Connection
The native HTTP transport (`porosh_native.rupokar_http`) is intentionally pinned to IPv4 loopback (`http://127.0.0.1:18427` by default, configurable via `RUPOKAR_SERVER_URL`).

To drive a remote desktop or workstation from a laptop without exposing an unauthenticated port on your LAN, forward the port over SSH:
```bash
ssh -N -L 18427:127.0.0.1:1234 <user>@<host>
```
Then point `server_url` at `http://127.0.0.1:18427` inside ComfyUI.

## Notes
- The 4-step H3 recipe attaches its DMAD acceleration adapter automatically. Use `lora_name` / `lora_strength` (for example `0.7`) to stack an optional cinematic/style LoRA.
- Enable `beta57_2step` for fast two-step H3 runs (`steps` is set to `2` and `teacache` is skipped).
- Reload the ComfyUI graph after updating server recipes or model paths.
