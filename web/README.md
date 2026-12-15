# Node appearance and tool guide

Porosh uses existing ComfyUI node colors and a lightweight, native sidebar tool guide. The guide provides functional Tabler outline icons, grouped node names, expandable categories, readable system typography and touch-friendly controls. Open the Porosh tab; use the native node search to add the listed tools.

- Nine individual, local SVG assets from [Tabler Icons v3.46.0](https://github.com/tabler/tabler-icons/tree/v3.46.0), with the original [notice](icons/TABLER_LICENSE.txt). No icon package or webfont is installed.
- System UI font stack; no additional font files, network font requests or framework.
- The stylesheet is loaded once and scoped to the Porosh guide/sidebar icon. Node class IDs, titles, parameters, graph serialization and other packages are unchanged. Existing default category colors are preserved.
- No polling, animation, canvas rendering hook, inference model, runtime external asset request or additional GPU operation in the tool guide. The only external link is user-initiated documentation navigation.
- Older frontends without the native sidebar registration API retain the existing category colors and omit the guide. Native ComfyUI canvas node typography and icons are unchanged; no unstable renderer override is used.

The categorized guide covers all registered development nodes. Node categories, guide entries and colours derive from the catalog, checked for parity. Existing custom colours are preserved.

The Photo Studio sidebar provides a bounded CPU editing canvas, project snapshots and native queue-based optional subject selection. Live browser open/edit/undo/redo/project/PNG round trip passed; later controls and native model execution remain unqualified.

The layer panel uses ComfyUI's native raster compositor; projects retain raster layer settings independently of the flattened edit canvas. Portrait controls and batch-recipe assembly are available in the sidebar.

Full workspace, graph image transfer and 16-bit PNG transport passed isolated live-browser and graph tests.

The editable layer panel includes source-space opacity/adjustment mask capture, ordered colour stacks, separate layer undo/redo and version-2 project saving.

The editor now has unified photo/layer history, thumbnail selection, pointer transforms in the composite preview, draggable curves, display histogram, explicit reduced-resolution drafts, clone and healing strokes.

Photo Studio uses muted rose node headers (#754658) and deep rose bodies (#422b35), with the existing local adjustments icon. Its guide groups current photo adjustment and transparency tools; future nodes appear only when implemented. Existing workflow node IDs and custom node colours remain unchanged.

Static and mocked-DOM checks validate the implementation. Live desktop/mobile appearance and actual browser resource measurements remain to be qualified in a separate test installation.
