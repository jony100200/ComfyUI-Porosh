# Encoder alignment

Porosh can project a donor encoder's hidden states into a target encoder's space. This is experimental support for benchmarking alternate encoders. Existing saved workflows continue to use their configured encoder.

- Import a local key only with its SHA-256, expected metadata, independently identified donor and target, and a named token contract. The runtime supports the four tensor H3 affine format and its published streaming ridge revision, and PlatoKeys version 1 affine keys with a single layer or ordered stack. Learned projections, LoRA, target prefix/suffix tensors and pooled heads in the key container need their own contracts.
- Use a projection on CPU or prepare it once on an explicit XPU or CUDA device. Porosh folds centering and scale at import and retains FP32 projection weights. Device preparation retains a second copy if the caller keeps the CPU instance. CPU and XPU projection tests ran locally. CUDA remains unqualified.
- The existing conditioning cache keeps native and projected outputs separate. A projected entry includes the pinned encoder, key, target, token contract, and projection device type. References travel through the donor's native token input. Only metadata admitted by the target route is carried over or separately projected.
- The Krea 2 experiment uses the Qwen3.5-2B text route with its published 12-layer key. The route checks tap order and strips the calibrated system prefix. The separate H3 32B ridge route uses raw text and supplies H3's text tags. H3 vision references and the optional token-zero override need their own qualification. P-H3 has its own connector, Ming needs both learned queries and a direct context stream, and LongCat's UMT5 text and Whisper audio are separate inputs.

Offline calibration accepts streamed batches of paired CPU hidden states and an explicit work budget. UTF-8 span pooling operates on offsets that already refer to the same rendered prompt. Tokenizers must supply offsets from that prompt, and targets must handle their own special tokens.

Qualification holds the prompt, reference inputs, sampler, seed, dimensions, denoiser and VAE fixed. Compare native, the original key implementation, Porosh, and the compatible Ojon variant. Keep separate measurements for encoder loading, warm projection, cache hits, total runtime, and peak host and device memory. Assess the resulting media for prompt adherence, text, composition, reference identity and, for video, motion and audio timing. Projection accuracy by itself only establishes agreement on the tested hidden states.

Run the CPU regression suite with `python -B -m unittest discover -s tests -q`.
