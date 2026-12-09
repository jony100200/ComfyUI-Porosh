# Photo Studio

Everyday photo editing inside ComfyUI: cut out, clean edges, adjust, repair, compose and deliver. Keep simple jobs CPU-first. Add a model only when it solves a measurable problem. The planned mini photo editor supports common layered editing and repeatable recipes, not full Photoshop parity.

## P0 workspace preview
The interactive Photo Studio sidebar and Photo Recipe (CPU) node now share a bounded processing core. Open a photo, paint or import a selection, apply CPU adjustments, masks, filters, keying, edge polish, transforms and small-region repair, then export. Native raster layers are available through graph nodes; automatic background selection uses the native queue and is unqualified.

## Portrait, layers and batch development update
Native Portrait Finish, Tone Match and Photo Batch nodes are implemented. The sidebar supports explicit donor/reference selection, CPU retouching, a native raster-layer project with preview/apply, and portable batch recipe assembly.

## Customer-focused P0 update
Use Send to Photo Studio -> Open graph photo -> edit -> Return to graph -> Receive from Photo Studio. A Full workspace button expands the same editor. Lossless 16-bit PNG transport and basic operations up to 8 Mi pixels are supported; specialist operations remain bounded at 4 Mi pixels. CPU U2Net cutout passed actual inference; current host needs an explicitly configured working ONNX runtime.

## Non-destructive layers
Start a layer project, add adjustments to a raster layer and edit their values; preview always starts from that layer's stored source. Paint an opacity or adjustment mask on the source canvas and capture it back into the selected layer. Preview and save version-2 editable layers or apply a composite for graph delivery. Curves, colour balance, fill and clone controls also work on the active photo.

## P1 editor interactions
The main Undo/Redo and layer history controls now share the document history. Save project retains photo and layer state. Select a layer using its thumbnail, preview it and drag on the composite preview in Move, Scale or Rotate mode. Curves support draggable anchor heights; the photo controls show an RGB display histogram and optional 512-pixel draft previews. Use Clone source, Clone brush or Healing brush for small selected defects.

## Current local development status

| Task | Available in this development checkout | Next |
| --- | --- | --- |
| Basic photo adjustment | Photo Adjust: brightness, contrast, saturation, gamma, strength and optional mask; RGB/RGBA, CPU | Real-image comparison, hue/exposure/levels and useful preset stack |
| Cutout | Native ComfyUI or compatible external segmentation can supply masks | Lightweight single-image and batch cutout route, benchmark CPU |
| Alpha edges | Alpha Refine & Inspect: detect/colour cleanup, conservative and opacity-preserving | Explicit unmatte, optional spill removal, feather/choke and hidden RGB padding |
| Advanced transparency | Alpha Extract and optional PixelMatte wrapper | Real checkpoint, hardware and quality qualification; no default heavyweight model |
| Selective repair | Existing Region Crop and Selective Stitch | Manual paint/mask UX, deterministic fill, compare against model inpainting |
| Resize and detail | Existing Deterministic Enhance and experimental super-resolution routes | Reuse in photo recipes, not duplicate |
| Compose/review/export | Native ComfyUI and compatible external tools | Alpha-aware comparison, background preview, safe transparent PNG and bounded folder delivery |

Photo Adjust and alpha tools share the `Porosh/05 Photo Studio` category, with muted rose header `#754658` and body `#422b35`. Existing node IDs stay stable. Other shared tools remain in their existing groups. Future entries are not advertised as implemented.

## Workflow by hardware

- CPU-first: native loading, selection/fast cutout where supported, explicit opacity, edge inspection/correction, colour/filter/resize, transparent save. Benchmark 8 and 16 GB RAM, not a guaranteed minimum.
- Modest GPU: optional segmentation, conventional matting, region-only repair. Measure device memory and time.
- Advanced GPU: optional PixelMatte refinement or AlphaAnything extraction, with real original and compressed comparisons. No automatic expensive fallback. Generative extraction may alter subject appearance or geometry.

## Engineering and UX

One responsibility per node, shared pure functions behind thin ComfyUI adapters, explicit inputs/outputs and validation, no legacy package dependency. Prefer tested existing algorithms, extracting only independently useful functions with regression tests. Use stable IDs, lazy model imports, explicit device choice, clear failure messages, bounded memory, no hidden downloads or polling. Preserve originals, default to no-op for adjustments, document mask polarity (opacity white = keep; editing mask white = edit), preserve alpha in colour adjustments, avoid blanket erosion/despill. Use local icons/system fonts, native controls, readable labels, keyboard/touch access; do not override canvas rendering. Benchmark before making hardware claims.

## Roadmap and acceptance

| Priority | User-facing deliverable | Acceptance |
| --- | --- | --- |
| P0 | Everyday cutout and photo adjustment | CPU path, original pixels unchanged outside mask, verified alpha PNG, neutral defaults exact |
| P0 | Edge polish | White/black/coloured composites, hair/glass/hard edges; explicit optional unmatte/despill/choke; no silent loss of fine alpha |
| P1 | Mask and repair | Brush/erase/fill selection, crop/repair/stitch, outside-mask equality, reviewed output |
| P1 | Batch and presets | Bounded sequential processing, predictable names, no overwrite by default, per-file success/failure receipts |
| P1 | Premium matting | Matched baseline vs PixelMatte and AlphaAnything, original vs Ojon variants, measured time/RAM/VRAM and actual quality |
| P2 | Composition and preview | Useful layers/composite, wipe/side-by-side and black/white/checkerboard, alpha-safe export; only build missing features |

## Mini photo editor: one workspace, two ways to work

The goal is a small practical photo editor inside ComfyUI, not just a palette of processing nodes and not a replacement for every desktop publishing feature.

- Interactive mode: open an editing canvas, drag/drop or paste images, select a region, edit layers and masks, inspect the result, undo/redo and export.
- Graph mode: use the same deterministic operations as composable nodes; save a recipe and apply it to a folder. Interactive edits compile to explicit settings/operations rather than a second unrelated image-processing engine.
- Model-assisted mode: route the selected area to a user-connected edit model, inspect a candidate and accept it as a separate repair layer. Never automatically trigger a model for slider motion.

### Reuse the native layer system

The installed Windows ComfyUI source contains `comfy_extras/nodes_compositor.py` with AddLayer, ImageCompositor (Create Layered Image), LayersFromBoundingBoxes, version-1 LAYERS documents and a 50-expanded-layer limit. It also contains `comfy/bg_removal_model.py`. These are source-presence checks, not live execution results. Verify installed frontend/editor and APIs before depending on them.

Use native raster composition, placement, blend, opacity and masks where supported. Keep a small versioned Porosh edit recipe for non-destructive operations not represented by native raster LAYERS (e.g. editable adjustment recipes, selection state, history). Do not invent a competing native layer type or duplicate the compositor. Keep source pixels and derived preview separate. Native saved compositor settings may become stale when inputs change; expose that state rather than silently discarding edits. On older builds, ordinary IMAGE/MASK graph nodes remain usable; unsupported workspace features report requirements.

### Workspace layout (planned)

Top bar: open/paste, undo/redo, zoom/fit, before/after, save/export. Left: select, brush/erase, fill, crop/transform, cutout, repair, picker. Center: pan/zoom canvas with alpha checkerboard and original/candidate comparison. Right: layer stack, mask thumbnail, visibility/opacity/blend and context-specific adjustment controls. Bottom: optional model prompt, execution status and explicit Apply/Accept/Cancel. Use muted rose accents already assigned to Photo Studio, native theme, keyboard shortcuts only while editor has focus, local icons, responsive controls. No animated decorative UI, global hotkey interception or background GPU work. Preview resolution may be reduced; final apply works on source pixels within resource limits.

### Feature scope and order

| Priority | Capability | Implementation boundary |
| --- | --- | --- |
| P0 | Open, drag/drop/paste, native layer stack, pan/zoom/fit, crop/resize/rotate/flip | Reuse native editor and operations first; verify RGB/alpha geometry and saved state |
| P0 | Rectangular/lasso selection, mask brush/erase, invert/add/subtract, grow/shrink/feather | One selection contract; native primitives where available; white=selected, separate foreground opacity |
| P0 | Basic cutout and chroma key | Native lightweight backend, explicit device; no download on startup; reuse proven independent legacy logic |
| P0 | Edge polish and transparency preview | Extend existing alpha core; known matte unmix, optional spill correction, explicit choke/feather and RGB padding; preserve alpha by default |
| P0 | Photo adjustment, simple filter presets, before/after | Shared CPU functions; hue/exposure/levels, blur/sharpen, B&W; no duplicate processing implementation |
| P0 | Save/export and undo/redo | Bounded undo by byte budget; never overwrite original by default; verify transparent PNG and mask export; project round trip |
| P1 | Non-destructive composition | Native layer ordering/transform, visibility/opacity/blend; editable adjustment settings, text, shadow/outline only as useful gaps |
| P1 | Retouch and repair | Region fill, clone/heal where justified; use existing Porosh crop/stitch and lazy candidate gate; outside-mask exactness |
| P1 | Batch and reusable edits | Save versioned recipes, explicit selection policy (per-image mask or reusable normalized geometry), sequential mixed-size processing, cancellation/receipts |
| P1 | Premium optional AI | PixelMatte and AlphaAnything separately qualified; selection, inpaint, outpaint, enhance via existing connected models; no forced large model |
| P2 | Advanced filters and exchange | Curves, LUTs, colour balance, gradients, richer brush tools, ORA/PSD only after testing round-trip fidelity and scope |

### Release gate

Demonstrate a CPU-only editing session without any optional model: open a photo, select, adjust, repair a small area deterministically, layer/composite, undo/redo, export and replay a recipe on a folder. Measure memory/time on a weak PC and test browser focus, save/reopen, cancellation, source preservation, mask polarity, alpha round-trip and parity between workspace and graph. Add lightweight and premium AI tests separately. P0/P1/P2 editor implementation and isolated CPU/browser checks have progressed substantially; representative workload and hardware qualification remain open. Do not market a complete mini editor before the release gate passes.

## Model Show — photo editing without Photoshop

Demonstrate a CPU-first workflow, difficult transparency, manual selective edits, repeatable filters, and folder batches. Use identical fixtures and compare time, memory, quality and cleanup effort. Include easy cases where older lightweight tools win. Do not claim a replacement before live qualification.

## P2 controls now available in the local development build

Start a layer project, then add a text or gradient layer. Expand the layer’s design and effects controls to edit it, add an outline or shadow, and preview through the native compositor. Under Editable adjustments, add LUT and load a 3D `.cube` file (2–33 grid); save/load the layer colour preset to reuse the stack. Save the Porosh project to retain all parameters. Export OpenRaster for raster-layer exchange; this bakes adjustments, effects and transforms at 8-bit precision. Import supports flat stacks only.
