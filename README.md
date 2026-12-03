# ColorPipe

ColorPipe is a dependency-free Rust computation engine for color-profile transforms, linear-light alpha compositing, deterministic tile rendering, and PPM/PAM interchange. It deliberately keeps encoded RGB, linear RGB, and alpha representation separate so that a caller can reason about every conversion.

The public library exposes four complete paths:

- encode or decode a versioned render configuration, including a real v1 reader and v1 writer used to generate representative legacy material;
- import matrix/TRC-type ICC profiles (`rXYZ/gXYZ/bXYZ` matrices plus `curv`/`para` TRC tags) through `colorpipe::IccProfile::parse` / `ColorProfile::from_icc`, and carry them in the version-3 configuration format with byte-stable round trips;
- transform encoded pixels through RGB primary matrices, Bradford white-point adaptation, transfer functions (including sampled ICC curve tables and parametric TRCs), and explicit gamut mapping;
- composite straight or premultiplied layers in a linear working profile with Porter-Duff source-over and blend modes;
- partition a frame into non-overlapping cores with halo sampling, run deterministic worker threads, assemble only complete results, and compare them with scalar whole-frame reference operations.

`cargo run --bin colorpipe-demo -- demo.pam` creates a synthetic RGBA gradient, converts it into the linear working profile, renders a radius-two blur through non-divisible tiles, converts back to the output profile, and writes a 16-bit PAM file. The printed receipt includes dimensions, tile count, and a stable pixel checksum. The binary is an example driver; the product interface is the Rust library.

## Contracts

- Component values must be finite. Alpha is always in `0..=1`; alpha-zero pixels canonicalize to transparent black.
- Color mixing happens in a linear working profile. Transfer curves are decoded before matrix conversion and encoded only at the output boundary.
- Every tile core covers an output pixel exactly once. Halo pixels are sampled according to an explicit clamp, mirror, or transparent border rule.
- Worker completion order is not publication order. Tile results are committed by stable tile id only after every tile succeeds.
- Portable raster decoders enforce a caller-supplied pixel limit before allocating the image.
- Configuration v2 carries a CRC32 and explicit white points. The v1 reader supplies its historical D65 and maximum-image defaults.
- Configuration v3 adds kind-tagged profile records: classic chromaticity/transfer records (byte-identical to v2 bodies) and matrix/TRC records that store the exact 3x3 ICC colorant matrix (f64), chromaticities and white point, and the full TRC (scalar gamma, sampled `curv` tables, or `para` parametric curves, including per-channel TRCs). `RenderConfig::encode` / `encode_v3` write v3; `RenderConfig::decode` accepts v1, v2 and v3. `encode_v2` and `encode_v1_legacy` reject profiles that cannot fit the legacy records instead of emitting unreadable bytes.
- Matrix/TRC ICC input is validated at parse and config-validation time: non-finite or singular colorant matrices (determinant below the invertibility threshold) and out-of-range curves (gamma outside `0.1..=10`, table entries outside `0..=1`, wrong parametric parameter counts) are rejected with `ColorPipeError::SingularMatrix` / `InvalidProfile` / `Decode`.
- ICC matrix tags are D50-PCS-referenced, so an ICC-derived profile carries D50 as its adaptation white; entering the default D65 linear-sRGB workspace applies the existing Bradford D50→D65 adaptation and maps profile white to working white. Re-encoding a v3 configuration reproduces the same bytes and the same transform results; the frozen v1/v2 configurations and the built-in sRGB / Display-P3 entries keep their exact numerical results (the demo PAM output is byte-identical to the baseline).

## Verification

Run `cargo test --all-targets`. Unit tests cover matrix inversion, profile round trips, transfer-function knees and table/parametric TRCs, ICC parsing of hand-built and real matrix/TRC fixtures, singular-matrix and out-of-range-curve rejection, v3 config round trips, alpha invariants, non-divisible tile coverage, border sampling, failure-before-publication, portable raster round trips, and configuration corruption. Integration tests compare tiled blur with an independent whole-frame scalar reference across all border modes, exercise the full color → composite → tile → encode path, and cover end-to-end ICC input: raw ICC parsing, v3 byte-stable round trip, identical transforms after re-decode, D50→D65 white adaptation, rejection paths, ICC composite/output use, and v1/v2 plus sRGB/P3 compatibility.
