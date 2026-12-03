# ColorPipe

ColorPipe is a dependency-free Rust computation engine for color-profile transforms, linear-light alpha compositing, deterministic tile rendering, and PPM/PAM interchange. It deliberately keeps encoded RGB, linear RGB, and alpha representation separate so that a caller can reason about every conversion.

The public library exposes four complete paths:

- encode or decode a versioned render configuration (v1, v2, and v3), including a real v1 reader and v1 writer used to generate representative legacy material; v3 carries three independent transfer curves per profile (named curves or validated lookup tables), and decoding v1/v2 and re-emitting v3 migrates the single legacy curve to three identical channels with no result drift;
- transform encoded pixels through RGB primary matrices, Bradford white-point adaptation, transfer functions, and explicit gamut mapping;
- composite straight or premultiplied layers in a linear working profile with Porter-Duff source-over and blend modes;
- partition a frame into non-overlapping cores with halo sampling, run deterministic worker threads, assemble only complete results, and compare them with scalar whole-frame reference operations.

`cargo run --bin colorpipe-demo -- demo.pam` creates a synthetic RGBA gradient, converts it into the linear working profile, renders a radius-two blur through non-divisible tiles, converts back to the output profile, and writes a 16-bit PAM file. The printed receipt includes dimensions, tile count, and a stable pixel checksum. The binary is an example driver; the product interface is the Rust library.

## Contracts

- Component values must be finite. Alpha is always in `0..=1`; alpha-zero pixels canonicalize to transparent black.
- Color mixing happens in a linear working profile. Transfer curves are decoded before matrix conversion and encoded only at the output boundary.
- Every tile core covers an output pixel exactly once. Halo pixels are sampled according to an explicit clamp, mirror, or transparent border rule.
- Worker completion order is not publication order. Tile results are committed by stable tile id only after every tile succeeds.
- Portable raster decoders enforce a caller-supplied pixel limit before allocating the image.
- Configuration v2 carries a CRC32 and explicit white points. The v1 reader supplies its historical D65 and maximum-image defaults; v1/v2 bytes are always read with their original semantics. Configuration v3 keeps the v2 scalar header and CRC32 and replaces each profile's single transfer with three per-channel curve descriptors (tags `0..=3` mirror the legacy curves, tag `4` is a count-prefixed `f32` table). v3 writes are deterministic and fully validated; truncated streams, unknown curve tags, and table counts/entries outside the allowed bounds are rejected before any table allocation. Reading v1/v2 and writing v3 expands the one legacy curve into three identical channels, so the three channel results are unchanged.

## Verification

Run `cargo test --all-targets`. Unit tests cover matrix inversion, profile round trips, transfer-function knees, per-channel curve tables and inversion, alpha invariants, non-divisible tile coverage, border sampling, failure-before-publication, portable raster round trips, and configuration corruption. Integration tests compare tiled blur with an independent whole-frame scalar reference across all border modes, exercise the full color → composite → tile → encode path, and verify the v3 round trip, stable encoding, v1/v2 → v3 migration with bit-exact three-channel results, and rejection of truncated / unknown-curve / over-limit-table input before allocation.
