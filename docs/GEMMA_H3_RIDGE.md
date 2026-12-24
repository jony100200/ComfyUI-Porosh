# Gemma E2B H3 Text Route (experimental)

Projects native ComfyUI Gemma text hidden states into H3 text-conditioning space using a pinned local affine projection artifact.

## Usage

1. Place a verified route manifest inside the registered `porosh_encoder_routes` directory using `h3-video-gemma-ridge` (or `h3-image-gemma-ridge` for image workflows).
2. Pin the donor, projection, and target identities and reference the local projection key.
3. Place the target Qwen tokenizer as `h3_qwen_tokenizer.json` beside the key.
4. Wire **Porosh Load Aligned Encoder** into the `CLIP` input of the native H3 conditioning node.

## Design

- Captures only the six required Gemma hidden-state taps and reorders projection blocks once at load time.
- Computes UTF-8 span geometry once per uncached prompt with bounded tiled reductions.
- Folds centering and scale into a single FP32 affine pass and caches outputs under the full route identity.
- Uses an atomic no-overwrite rename fallback on filesystems without hard-link support.

## Limits

- Text-only conditioning; reference images, audio/video references, and vision projections are not supported by this route.
- No automatic downloads.
