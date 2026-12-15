# What's next for Porosh

Porosh is a toolkit for making and refining images and videos in ComfyUI. Updates focus on helping you finish better work with less repeated processing.

## Available now — December 15 main-branch update

- 59 registered nodes, with a synchronized categorized sidebar and existing workflow IDs retained.
- Native Rupokar video/audio integration, last-frame continuation and preview text-to-image node.
- Local LLM film writing, scene prompt extraction and text export.
- Reusable reference packages, storyboard/video reference tools, native character sheets and optional Rust reference hashing.
- CPU photo editing, masks, layers, colour adjustment, filters, batch recipes and selective image/video repairs.
- Natural video finishing with exact source-audio preservation and graceful grade-only fallback when facial detection is unavailable.
- Video scene selection and compact H3 editing masks; optional reference optimization and latent enhancement remain experimental.

See [the December update](docs/NEWS.md) for qualification and limitations. The existing tagged preview remains separate from the latest main branch.

## Coming next

- **Native backend qualification:** publish installable platform wheels, verify clean installations, expand image and continuation tests, and qualify physical low-memory GPUs independently of the 4 GiB engine budget.
- **Cinematic finishing:** compare temporal upscalers such as RelayVSR and Kandinsky on identical source footage; qualify tracked face corrections, continuity, lip synchronization and 1080p delivery. No new bundled upscaler weights are implied.
- **Release reliability:** automated node catalog, dependency, CPU regression and native parity checks; preserve saved workflows and test real Intel and NVIDIA paths.

- **Reusable references:** Keep character, clothing and location references together and reuse them across scenes without unnecessary re-encoding.
- **Storyboard production:** Plan a sequence from one multi-panel image and guide individual shots with reusable references.
- **Better video repairs:** Track a moving subject, refine selected details and preserve accepted parts of the footage.
- **Easier controls:** A clearer library and sidebar, practical workflows and more before/after examples.
- **Lighter local generation:** Test compatible shared encoders and reference caching to reduce repeated work while protecting output quality.
  - The projection foundation reads pinned H3 and stacked Plato keys and separates projected conditioning from the native cache. The Krea 2 and H3 32B text routes are in qualification. Rendered quality, NVIDIA, and quantized encoder comparisons are open. [See the encoder qualification scope](docs/ENCODER_ALIGNMENT.md).
- **Presenter production:** Qualify model-independent face repair, identity preservation, temporal review and reusable speech-driven shots on existing video models. Measure duration-aware generation, conditioning reuse and native acceleration before claiming production speedups. The independent H3 Gemma text route has completed a video test; exact speech and reference-media support remain experimental.
- **Hardware guidance:** Practical settings for Intel Arc and NVIDIA, plus easier installation.

## Next — shared still and video finishing

- Apply portrait detail recovery and tone correction to stills or aligned video frames, preserving unselected areas and opacity.
- Review motion-compensated repair changes to catch flicker before accepting a candidate.
- Qualify actual reference-guided face and hand repairs and complete production exports with source audio. CPU detail recovery does not reconstruct missing geometry.

See [shared media finishing](docs/SHARED_MEDIA_FINISH.md) for controlled clip results and remaining checks.

## Next — Photo Studio: a mini photo editor inside ComfyUI

- **Editing workspace:** open, paste or drop a photo; select and paint, use layers and masks, adjust, compare, undo and export. Build on native ComfyUI layer composition; keep graph operations usable independently.
- **Cut out:** remove backgrounds from single photos or folders with lightweight local segmentation; choose a subject manually when necessary.
- **Clean edges:** inspect alpha, fix white/black fringes and spill, preserve fine strands and soft transparency; optional deliberate feather/choke and sprite RGB padding.
- **Adjust & filter:** fast CPU colour, exposure, contrast, saturation, gamma and reusable masked filter presets; resize, sharpen and crop using existing tools.
- **Repair & paint:** mask painting, region fill and selective inpainting with original pixels protected outside the selected region.
- **Compose & deliver:** compare on contrasting backgrounds, export transparent PNGs, apply repeatable edits in bounded batches without overwriting originals.
- **Optional premium extraction:** qualify AlphaAnything and PixelMatte against lightweight baselines before recommending an upgrade. Publish actual hardware, quality and time results, including CPU-only workflows.
- **One coherent toolkit:** consolidate useful general editing functionality from the retiring legacy suite; preserve saved graphs until migration is verified. No dependency on the new 3D application.

- **Portrait & character finishing:** restore original fine texture, match repaired region tones, use controlled skin retouching and region-specific detail without unnecessary rerendering.
- **Reusable editing recipes:** one set of operations for interactive editing and bounded folder batches; model-free first, optional AI on demand.

A first CPU editing workspace and graph recipe are implemented, with a live browser round-trip test. Native layer integration is qualified in graph mode; the full layer workspace and automatic removal are not yet production-qualified. Portrait texture restoration, tone matching, retouch, editable raster-layer projects and sequential photo batches now pass isolated CPU integration tests. Production-model and representative-photo qualification remains open. Direct graph/editor handoff, full workspace, lossless 16-bit PNG transport and lightweight CPU cutout now pass isolated tests. See [Photo Studio](docs/PHOTO_STUDIO.md) for how to use it and current limits.

The editable raster-layer preview now supports separate opacity/adjustment masks, ordered colour corrections and version-2 layer projects. Curves, colour balance, fill and clone controls are implemented. Next: simpler unified document UX, faster previews, practical composition and visual asset qualification.

The six P1 editor interaction features are implemented and isolated browser-tested: unified document history, thumbnails, preview-canvas transforms, draggable curves/histogram, draft previews and clone/healing brushes. P2 text, gradient, shadow, outline, LUT, colour preset and flat OpenRaster exchange passed isolated browser acceptance. Real-world release qualification remains open.

## Current development — consolidate and optimize

- One shared filter engine now covers eighteen effects and eighteen adapted finishing presets across photo editing, layer adjustment recipes, graph colour batches and folder processing.
- Reduced masked-blend allocations and eliminated wasted zero-strength donor restoration.
- Compared legacy and bounded RGB restoration on three generated assets, migrated a copy of a two-node colour/filter chain and tested it in isolated ComfyUI. Source-resolution presenter clip export with copied AAC audio passed a short controlled test. Full legacy migration and production acceptance remain open; no packages retired.

Upcoming features are not yet available as finished workflows. No promised release dates. Tell us which workflow would save you the most time in [GitHub Issues](https://github.com/jony100200/ComfyUI-Porosh/issues).
