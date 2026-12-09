# Porosh Character Sheet (Rust)

**Every view of a character on one labelled sheet: a title on top and a name under each picture.**

## How to use
Connect the views as one batch (join separate views with ImageBatch) or as several inputs one after another. Write one name per line in `names`, in the order of the pictures (default Face, Front, Side, Back). `columns` 0 picks a layout automatically; `cell_size` is the longest side of each picture on the sheet.

## What you get
One IMAGE: the finished sheet, ready to save. Pictures keep their shape and are shrunk to fit their cell; nothing is cropped.

## Requirements and limits
Runs on the CPU in Rust, using every core; no model weights. Needs the `porosh_native` wheel installed into ComfyUI's Python: build it from `native/` (see `native/README.md`) or use a wheel from Releases; without it the node still loads and its error message says what to install. The title and names use the bundled Inter font (SIL Open Font License, `Assets/fonts/Inter-OFL.txt`).
Measured on 4 views of 768x1344 with names and title: 234 ms, versus 369 ms for a Python grid node doing the same.

Node ID: `PoroshCharacterSheet`.
