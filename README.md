# ColorPipe

ColorPipe is a dependency-free Rust computation engine for color-profile transforms, linear-light alpha compositing, deterministic tile rendering, and PPM/PAM interchange. It deliberately keeps encoded RGB, linear RGB, and alpha representation separate so that a caller can reason about every conversion.

The public library exposes four complete paths:

- encode or decode a versioned render configuration, including a real v1 reader and v1 writer used to generate representative legacy material;
- transform encoded pixels through RGB primary matrices, Bradford white-point adaptation, transfer functions, and explicit gamut mapping;
- composite straight or premultiplied layers in a linear working profile with Porter-Duff source-over and blend modes;
- partition a frame into non-overlapping cores with halo sampling, run deterministic worker threads, assemble only complete results, and compare them with scalar whole-frame reference operations.

`cargo run --bin colorpipe-demo -- demo.pam` creates a synthetic RGBA gradient, converts it into the linear working profile, renders a radius-two blur through non-divisible tiles, converts back to the output profile, and writes a 16-bit PAM file. The printed receipt includes dimensions, tile count, and a stable pixel checksum. The binary is an example driver; the product interface is the Rust library.

## Recoverable tile receipts

`colorpipe::receipt` adds crash-safe, binding-checked receipts so a tile render can continue in a later process after only some tiles finished.

- A `JobBinding` fingerprints every input that can affect a tile core: the canonical v2 `RenderConfig` bytes (tile width/height, halo, border mode, profiles, precision and the rest), the exact input image's little-endian `f32` pixel bits (CRC32 plus FNV-1a64), the canonical `TilePlan` (image size, grid, every core/sample rectangle and halo offset), and the kernel identity (`KernelKey` for `IdentityKernel` and `BoxBlur`, with a custom tag for third-party kernels). The binding's FNV-1a64 hash is the content-addressed generation `JobId`.
- `ReceiptStore` keeps one directory per generation under `<root>/jobs/<job-id>/`: `header.bin` (the sealed binding), `tiles/<tile-id:08x>.core` (one atomically temp-written, fsynced and renamed record per completed core, with payload and envelope CRC32s, full plan-identity, length and per-pixel validity checks), and `commit.bin` (the stable commit order plus the assembled output CRC32). `MemoryReceiptStore` and the `ReceiptBackend` trait provide an in-memory backend and decorator points.
- On resume, only cores that decode and pass every verification check are reused; truncated, checksum-bad, geometry-mismatched or invalid cores are reported as rejected and re-rendered. Missing and rejected tiles run through the same deterministic worker pool as `render_tiled`, and each successful core is persisted immediately. A tile failure still returns an error and publishes no image, while every earlier core remains durable for the next resume.
- Generations are isolated by their binding id. Changing tile size or halo — or any other bound configuration or input pixel — computes a new `JobId` and therefore a new directory: old receipts are invalid for the new request, are never read as if they belonged to it, and a failed-tile rerun writes only its own tile record inside its own generation, never another generation's files. Explicit cleanup is available via `ReceiptStore::remove_job` / `remove_binding`.
- Assembly always iterates `TilePlan::tiles` in stable tile-id order, exactly like the one-shot path. A resumed render is therefore pixel-for-pixel identical to a complete `render_tiled`/`ColorEngine::render_kernel` render and returns an equal `RenderReceipt` (same pixel CRC32, config CRC32 and `committed_tiles` sequence).

The engine entry point is `ColorEngine::render_kernel_recoverable(&image, kernel, failures, &store)` (with `render_kernel_resumable` and `render_kernel_with_receipt_dir` convenience aliases); the tile-layer entry is `colorpipe::render_tiled_with_receipts`. The `colorpipe-recover` driver demonstrates a real process boundary:

```sh
cargo run --bin colorpipe-recover -- once full.pam --workers 1
cargo run --bin colorpipe-recover -- run store/ crash.pam --workers 1 --crash-after 4  # hard exit 13 after 4 cores
cargo run --bin colorpipe-recover -- resume store/ resumed.pam --workers 1             # reused=4 computed=12
cmp full.pam resumed.pam                                                               # byte-identical PAM
```

## Contracts

- Component values must be finite. Alpha is always in `0..=1`; alpha-zero pixels canonicalize to transparent black.
- Color mixing happens in a linear working profile. Transfer curves are decoded before matrix conversion and encoded only at the output boundary.
- Every tile core covers an output pixel exactly once. Halo pixels are sampled according to an explicit clamp, mirror, or transparent border rule.
- Worker completion order is not publication order. Tile results are committed by stable tile id only after every tile succeeds.
- Recoverable receipts bind configuration, input pixels and the tile plan (plus kernel identity); only cores passing checksum, identity and validity verification are reused. Receipt generations are content-addressed and isolated, so a tile-size or halo change invalidates old receipts and a failed-tile rerun never touches another generation. Resumed output is pixel-identical to a complete render with the same stable commit order.
- Portable raster decoders enforce a caller-supplied pixel limit before allocating the image.
- Configuration v2 carries a CRC32 and explicit white points. The v1 reader supplies its historical D65 and maximum-image defaults.

## Verification

Run `cargo test --all-targets`. Unit tests cover matrix inversion, profile round trips, transfer-function knees, alpha invariants, non-divisible tile coverage, border sampling, failure-before-publication, portable raster round trips, configuration corruption, receipt binding/invalidation, core tamper detection, generation isolation and resume equivalence. Integration tests compare tiled blur with an independent whole-frame scalar reference across all border modes, exercise the full color → composite → tile → encode path, and verify crash→resume equivalence through the `colorpipe-recover` subprocess (including a hard exit after a fixed number of durable cores and byte-identical PAM output).
