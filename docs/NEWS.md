# Porosh — latest update

## December 15, 2026 — Local production and native integration

This main-branch update brings together 59 custom nodes in the unified Porosh toolkit. Existing saved workflow IDs are retained. No model weights are bundled.

### What you can expect

- **Rupokar in ComfyUI:** send video and audio generation to the independent native engine without loading the same diffusion weights in ComfyUI. Last-frame continuation and a preview text-to-image node are included. [Setup and limits](../Rupokar/README.md).
- **Write and plan a film locally:** connect an existing compatible local LLM, write a structured short film, select scene prompts and export text. [Film writer](LOCAL_FILM_WRITER.md).
- **Photo Studio:** CPU photo adjustment, masking, layers, batch recipes, colour and detail tools. [Guide](PHOTO_STUDIO.md).
- **Reusable references and native character sheets:** organize reference media and create labelled sheets; optional streaming Rust hashing reduces repeated file handling. [Reference library](REFERENCE_LIBRARY.md).
- **Video finishing:** single-shot CPU grading, optional tracked facial detail and source-audio preservation. On OpenCV builds without the face detector, grading still works and the receipt reports the limitation. [Guide](NATURAL_VIDEO_FINISH.md).
- **Scene selection and editing:** select a source clip, prepare H3 redraw/protect masks and explore opt-in reference/latent acceleration. The acceleration adapters require their own compatible local backends and remain experimental. [Video remix](VIDEO_REMIX.md).
- **A consistent toolkit:** node registration and sidebar catalog use matching IDs; existing saved graph IDs are preserved.

### Qualification

The reconciled package imported in the Intel XPU ComfyUI Python environment with all 59 node IDs matching the catalog. Targeted tests passed for film writing, natural video finishing, Rupokar transport, native character sheets, reference manifests and reference packages. The installed native extension exposes character_sheet, reference_digest, h3_mask_reduce and rupokar_http.

The previously qualified Rupokar video workflow produced 512×288, 124 frames at 24 fps with audio in 199.66 seconds, reproducing the original engine output byte-for-byte. The 4 GiB inference threshold is an achieved engine milestone, not a claim that every GPU or complete enhancement workflow fits into 4 GB.

The text-to-image node, external remix acceleration, cross-platform clean builds, full GPU-dependent paths and representative production-photo quality still require qualification. The tagged RC2 release remains distinct from this main-branch update.

### Updating

For an existing clean Git checkout, run `git pull --ff-only` and restart ComfyUI. If you have local modifications, back them up first. For native nodes, rebuild/install the optional PyO3 extension into the actual ComfyUI Python environment using the [native build guide](../native/README.md). Keep original media and test a short clip before relying on a new workflow.

[Installation](../README.md#installation) · [Workflows](../workflows/README.md) · [Roadmap](../ROADMAP.md)

## December 1, 2026 — A simpler, lighter workflow

Added prompt/reference job preparation, reduced temporary memory for selected video regions, improved structured prompts and refreshed the public branding.
