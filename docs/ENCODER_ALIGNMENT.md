# Encoder Alignment (experimental)

Porosh supports projecting a donor text encoder's hidden states into a target encoder's space using a pinned local affine projection key. Existing workflows continue to use their configured encoders.

## Usage

- Supply a local projection key with its SHA-256, metadata, donor/target identifiers, and token contract. Supported container formats include the four-tensor H3 affine format (and streaming ridge revision) and PlatoKeys v1 single-layer or ordered-stack affine keys.
- Run projections on CPU or move the FP32 projection weights explicitly to `xpu` or `cuda`. Centering and scale are folded at import.
- Projected outputs are cached separately from native conditioning, keyed by encoder, projection key, target, token contract, and device type.

## Scope & Limits

- Supports text-only routes matching each manifest's declared token contract.
- Separate connectors, vision references, and audio inputs require their own explicit routes.
- No weights or keys are downloaded automatically.
