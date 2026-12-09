# Gemma E2B H3 text route (experimental)

Porosh's independent aligned encoder uses the existing native ComfyUI Gemma runtime and a pinned affine tensor artifact. No bundled H3 plugin source, calibration script, or UI is required.

## Usage
Place a verified route manifest in the registered porosh_encoder_routes directory. The manifest uses route h3-video-gemma-ridge (or h3-image-gemma-ridge with the matching target family), pins the donor, projection, and target identity, and references the local key. Supply the pinned Qwen target tokenizer as h3_qwen_tokenizer.json beside the key. Use Porosh Load Aligned Encoder as the CLIP input to the native H3 conditioning node. CPU projection is the initial qualified numerical path. No automatic model downloads.

## Runtime design
- Capture six native Gemma hidden-state taps only. Reorder the projection blocks at initialization, not the large state tensor during each matrix multiplication.
- Compile UTF-8 span geometry once per uncached request. Identity/gather fast paths, bounded tiled reduction otherwise.
- Fold the scalar and means into a single FP32 affine operation. Pin artifact identity and cache exact conditioning under the complete route contract.
- Keep explicit memory ownership and reject unexpected geometry, nonfinite output, changed inputs, and unsupported modalities.
- The donor BOS is excluded from the byte-overlap map. This is an independent experimental approximation, not proven parity with the published key's token-zero behavior.

## Scope
Text-only prompt conditioning. Quoted speech quality is not established. Reference images, reference audio/video, special H3 token conventions, speech-trained LoRA adapters and vision projections are not admitted by this route. Do not advertise those capabilities until independently implemented and tested.

## Evidence
125 regression tests passed on the source worktree; the actual 9216 x 5120 coefficient artifact was tested against a separately evaluated centered affine formula on synthetic states. Relative L2 error was at most 5.4e-7. CPU GEMM times were approximately unchanged. Earlier token-span planning improvements are separate microbenchmarks, not full video speed measurements. Live qualification: native Gemma defaulted to all taps despite CLIP layer selection; the owned instance now uses six explicit reset defaults. Conditioning completed on the second attempt, but Windows cache publication failed on a drive without hard-link support. The no-overwrite Windows rename fallback and graceful storage failure path passed regression tests and a real M: drive immutable bundle test. Full media generation remains to be qualified.
