# ColorPipe

ColorPipe is a dependency-free Rust computation engine for color-profile transforms, linear-light alpha compositing, deterministic tile rendering, and PPM/PAM interchange. It deliberately keeps encoded RGB, linear RGB, and alpha representation separate so that a caller can reason about every conversion.

The public library exposes four complete paths:

- encode or decode a versioned render configuration, including a real v1 reader and v1 writer used to generate representative legacy material;
- transform encoded pixels through RGB primary matrices, Bradford white-point adaptation, transfer functions, and explicit gamut mapping;
- composite straight or premultiplied layers in a linear working profile with Porter-Duff source-over and blend modes;
- partition a frame into non-overlapping cores with halo sampling, run deterministic worker threads, assemble only complete results, and compare them with scalar whole-frame reference operations.

`cargo run --bin colorpipe-demo -- demo.pam` creates a synthetic RGBA gradient, converts it into the linear working profile, renders a radius-two blur through non-divisible tiles, converts back to the output profile, and writes a 16-bit PAM file. The printed receipt includes dimensions, tile count, and a stable pixel checksum. The binary is an example driver; the product interface is the Rust library.

## Contracts

- Component values must be finite. Alpha is always in `0..=1`; alpha-zero pixels canonicalize to transparent black in whichever representation they are stored.
- Every `Image` carries an explicit `AlphaMode` declaration (`Straight` or `Premultiplied`). Each layer independently declares its own representation; callers move between representations only through `Image::to_representation`, which applies a premultiply at most once. Same-representation conversions are pixel-exact.
- Working-space compositing normalizes every layer to straight pixels from its own declaration, blends in a straight linear accumulator, and applies the configured output representation exactly once at the composite exit. The composite result therefore preserves the configuration's declaration and is equivalent to the straight reference when viewed as straight pixels.
- Tile rendering and the scalar reference both operate on straight components: a premultiplied image is converted once at the entry and its declared representation is restored at the exit, so tiled output carries the same `AlphaMode` and stays reference-equivalent.
- PPM/PAM interchange always carries straight samples. `encode_portable` unpremultiplies a premultiplied image once at the boundary (alpha is never re-applied), and every decoded image is declared `Straight`.
- Color mixing happens in a linear working profile. Transfer curves are decoded before matrix conversion and encoded only at the output boundary.
- Every tile core covers an output pixel exactly once. Halo pixels are sampled according to an explicit clamp, mirror, or transparent border rule.
- Worker completion order is not publication order. Tile results are committed by stable tile id only after every tile succeeds.
- Portable raster decoders enforce a caller-supplied pixel limit before allocating the image.
- Configuration v2 carries a CRC32 and explicit white points. The v1 reader supplies its historical D65 and maximum-image defaults.

## Verification

Run `cargo test --all-targets`. Unit tests cover matrix inversion, profile round trips, transfer-function knees, alpha invariants, non-divisible tile coverage, border sampling, failure-before-publication, portable raster round trips, and configuration corruption. Integration tests compare tiled blur with an independent whole-frame scalar reference across all border modes and exercise the full color → composite → tile → encode path.
