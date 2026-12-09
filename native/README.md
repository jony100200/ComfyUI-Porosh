# Porosh native (Rust)

The Rust part of Porosh nodes that need it, built as one Python extension, `porosh_native` (PyO3, abi3: one wheel for CPython 3.10 and newer).

- `src/lib.rs` — what Python calls (`character_sheet`).
- `crates/porosh-image` — picture type, Lanczos resampling, grid layout.
- `crates/porosh-text` — font loading, text drawing, labelled grids.

Build and install into ComfyUI's Python (needs Rust and `pip install maturin`):

```bash
maturin build --release -m native/Cargo.toml -o dist
<ComfyUI python> -m pip install dist/porosh_native-*.whl
```

Check: `cargo test --release --workspace` and `cargo clippy --release --workspace --all-targets -- -D warnings` in this folder.
