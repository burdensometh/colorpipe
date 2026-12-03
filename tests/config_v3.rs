//! Contract tests for configuration v3: per-channel transfer curves,
//! lossless migration of v1/v2 single-curve material, stable encoding with
//! full validation, and allocation-before-failure on malformed tables.

use colorpipe::color::{ChannelCurves, ColorProfile, ColorTransform, TransferCurve, TransferFn};
use colorpipe::config::{
    crc32, encode_v1_legacy, migrate_to_v3, RenderConfig, CURRENT_VERSION, VERSION_V3,
};
use colorpipe::error::ColorPipeError;
use colorpipe::pixel::{Image, Rgba};
use colorpipe::reference::convert_pixel_f64;
use colorpipe::ColorEngine;

const BIG: usize = 1 << 20;

fn gamma_profile(gamma: f32) -> ColorProfile {
    let base = ColorProfile::srgb();
    ColorProfile::from_single_transfer(
        base.red,
        base.green,
        base.blue,
        base.white,
        TransferFn::Gamma(gamma),
    )
}

fn sample_image() -> Image {
    let mut pixels = Vec::new();
    for y in 0..7u32 {
        for x in 0..11u32 {
            pixels.push(Rgba::new(
                (x * 3 + y * 5) as f32 / 30.0,
                (x * 7 + y * 2) as f32 / 28.0,
                (x + y * 3) as f32 / 22.0,
                0.9,
            ));
        }
    }
    Image::from_pixels(11, 7, pixels).unwrap()
}

fn recompute_crc(bytes: &mut [u8]) {
    let len = bytes.len();
    let checksum = crc32(&bytes[..len - 4]);
    bytes[len - 4..].copy_from_slice(&checksum.to_le_bytes());
}

#[test]
fn current_version_is_v3_and_v3_bytes_are_stable() {
    assert_eq!(CURRENT_VERSION, 3);
    let config = RenderConfig::default();
    let a = config.encode_v3().unwrap();
    let b = config.encode_v3().unwrap();
    assert_eq!(a, b, "v3 encoding must be deterministic");
    // The free-function form and the crate-root curve re-export are usable.
    assert_eq!(colorpipe::config::encode_v3(&config).unwrap(), a);
    assert_eq!(colorpipe::TransferCurve::Srgb, TransferCurve::Srgb);
    assert_eq!(&a[..4], b"CPCF");
    assert_eq!(a[4], VERSION_V3);
    // The canonical encoder is the v3 writer.
    assert_eq!(config.encode().unwrap(), a);
    let decoded = RenderConfig::decode(&a, BIG).unwrap();
    assert_eq!(decoded, config);
    assert_eq!(decoded.source.curves.r, TransferCurve::Srgb);
    assert_eq!(decoded.source.curves.g, TransferCurve::Srgb);
    assert_eq!(decoded.source.curves.b, TransferCurve::Srgb);
}

#[test]
fn v3_round_trips_independent_per_channel_curves_including_tables() {
    let base = ColorProfile::srgb();
    let table = vec![0.0_f32, 0.125, 0.35, 0.6, 0.85, 1.0];
    let source = ColorProfile::with_curves(
        base.red,
        base.green,
        base.blue,
        base.white,
        ChannelCurves {
            r: TransferCurve::Gamma(2.2),
            g: TransferCurve::Srgb,
            b: TransferCurve::Table(table.clone()),
        },
    );
    let p3 = ColorProfile::display_p3();
    let output = ColorProfile::with_curves(
        p3.red,
        p3.green,
        p3.blue,
        p3.white,
        ChannelCurves {
            r: TransferCurve::Rec709,
            g: TransferCurve::Gamma(0.45),
            b: TransferCurve::Linear,
        },
    );
    let config = RenderConfig {
        source,
        output,
        tile_width: 13,
        tile_height: 7,
        halo: 1,
        workers: 2,
        ..RenderConfig::default()
    };
    let bytes = config.encode_v3().unwrap();
    assert_eq!(bytes[4], 3);
    // Stable across repeated encodes even with heap tables.
    assert_eq!(bytes, config.encode_v3().unwrap());
    let decoded = RenderConfig::decode(&bytes, BIG).unwrap();
    assert_eq!(decoded, config);
    assert_eq!(decoded.source.curves.b, TransferCurve::Table(table));
    assert_eq!(decoded.output.curves.g, TransferCurve::Gamma(0.45));
}

#[test]
fn v3_table_curve_actually_changes_channel_evaluation() {
    let curve = TransferCurve::Table(vec![0.0, 0.25, 0.5, 0.75, 1.0]);
    // Uniform grid: x = 0.5 is the middle entry exactly.
    assert!((curve.decode(0.5) - 0.5).abs() < 1e-12);
    assert!((curve.encode(0.5) - 0.5).abs() < 1e-12);
    let gamma = TransferCurve::Gamma(2.2);
    assert_ne!(gamma.decode(0.5), TransferCurve::Linear.decode(0.5));
    // An engine built from a mixed-channel v3 config runs and stays finite.
    let base = ColorProfile::srgb();
    let source = ColorProfile::with_curves(
        base.red,
        base.green,
        base.blue,
        base.white,
        ChannelCurves {
            r: TransferCurve::Linear,
            g: TransferCurve::Srgb,
            b: gamma,
        },
    );
    let config = RenderConfig {
        source,
        ..RenderConfig::default()
    };
    let engine = ColorEngine::new(config).unwrap();
    let image = sample_image();
    let linear = engine.convert_source_to_working(&image).unwrap();
    for pixel in linear.pixels() {
        assert!(pixel.r.is_finite() && pixel.g.is_finite() && pixel.b.is_finite());
    }
}

#[test]
fn distinct_curves_are_applied_per_channel_through_transform() {
    // Same profile as source and destination => the linear matrix is the
    // identity; each channel is decoded with its own curve and encoded with
    // that same curve's inverse, so the round trip must return the input and
    // would drift if all channels shared one curve.
    let base = ColorProfile::srgb();
    let profile = ColorProfile::with_curves(
        base.red,
        base.green,
        base.blue,
        base.white,
        ChannelCurves {
            r: TransferCurve::Gamma(2.2),
            g: TransferCurve::Srgb,
            b: TransferCurve::Rec709,
        },
    );
    let transform = ColorTransform::new(profile.clone(), profile).unwrap();
    for rgb in [[0.0, 0.0, 0.0], [0.2, 0.4, 0.7], [0.5, 0.5, 0.5], [0.9, 0.1, 0.6], [1.0, 1.0, 1.0]] {
        let out = transform.convert_encoded(rgb, colorpipe::color::GamutMap::Clip);
        for channel in 0..3 {
            assert!((out[channel] - rgb[channel]).abs() < 1e-9, "channel {channel} drifted: in {rgb:?} out {out:?}");
        }
    }

    // A sampled table curve in one channel also round-trips via its inverse.
    let table_profile = ColorProfile::with_curves(
        base.red,
        base.green,
        base.blue,
        base.white,
        ChannelCurves {
            r: TransferCurve::Table(vec![0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]),
            g: TransferCurve::Linear,
            b: TransferCurve::Linear,
        },
    );
    let table_transform = ColorTransform::new(table_profile.clone(), table_profile).unwrap();
    for x in [0.0, 0.1, 0.27, 0.5, 0.73, 0.9, 1.0] {
        let out = table_transform.convert_encoded([x, 0.3, 0.6], colorpipe::color::GamutMap::Clip);
        assert!((out[0] - x).abs() < 2e-6, "table channel round trip: {x} -> {}", out[0]);
    }
}

#[test]
fn legacy_v1_and_v2_migrate_to_v3_without_channel_drift() {
    let srgb_base = ColorProfile::srgb();
    let cases: [(&str, ColorProfile, TransferFn); 5] = [
        (
            "linear",
            ColorProfile::from_single_transfer(
                srgb_base.red,
                srgb_base.green,
                srgb_base.blue,
                srgb_base.white,
                TransferFn::Linear,
            ),
            TransferFn::Linear,
        ),
        ("srgb", ColorProfile::srgb(), TransferFn::Srgb),
        ("rec709", ColorProfile::rec2020(), TransferFn::Rec709),
        ("gamma22", gamma_profile(2.2), TransferFn::Gamma(2.2)),
        ("gamma045", gamma_profile(0.45), TransferFn::Gamma(0.45)),
    ];
    for (_name, profile, transfer) in cases {
        let config = RenderConfig {
            source: profile.clone(),
            output: profile.clone(),
            ..RenderConfig::default()
        };

        for legacy_bytes in [
            encode_v1_legacy(&config).unwrap(),
            config.encode_v2().unwrap(),
        ] {
            let legacy = RenderConfig::decode(&legacy_bytes, 65536).unwrap();
            let v3_bytes = legacy.encode_v3().unwrap();
            assert_eq!(v3_bytes[4], 3);
            // The migration helper is exactly decode-old + encode-v3.
            assert_eq!(migrate_to_v3(&legacy_bytes, 65536).unwrap(), v3_bytes);
            let upgraded = RenderConfig::decode(&v3_bytes, BIG).unwrap();

            // The single legacy curve became three identical per-channel curves.
            for channel in 0..3 {
                assert_eq!(
                    upgraded.source.curves[channel],
                    TransferCurve::from_transfer(transfer)
                );
                assert_eq!(
                    upgraded.output.curves[channel],
                    TransferCurve::from_transfer(transfer)
                );
            }

            // Scalar f64 oracle: every channel result is bit-identical after
            // the old -> v3 -> decode migration.
            for rgb in [
                [0.0, 0.0, 0.0],
                [0.13, 0.40, 0.71],
                [0.5, 0.5, 0.5],
                [0.91, 0.22, 0.83],
                [1.0, 1.0, 1.0],
                [-0.25, 0.37, 1.4],
            ] {
                let before =
                    convert_pixel_f64(rgb, legacy.source.clone(), legacy.output.clone()).unwrap();
                let after =
                    convert_pixel_f64(rgb, upgraded.source.clone(), upgraded.output.clone())
                        .unwrap();
                assert_eq!(
                    before, after,
                    "channel drift for {rgb:?} under {transfer:?}"
                );
            }

            // Whole-image engine path: source decode and output encode must
            // produce the same f32 pixels before and after migration.
            let image = sample_image();
            let old_engine = ColorEngine::new(legacy.clone()).unwrap();
            let new_engine = ColorEngine::new(upgraded.clone()).unwrap();
            let old_linear = old_engine.convert_source_to_working(&image).unwrap();
            let new_linear = new_engine.convert_source_to_working(&image).unwrap();
            assert_eq!(old_linear.pixels(), new_linear.pixels());
            let old_out = old_engine.convert_working_to_output(&old_linear).unwrap();
            let new_out = new_engine.convert_working_to_output(&old_linear).unwrap();
            assert_eq!(old_out.pixels(), new_out.pixels());
        }
    }
}

#[test]
fn every_truncated_v3_prefix_fails() {
    let base = ColorProfile::srgb();
    let config = RenderConfig {
        source: ColorProfile::with_curves(
            base.red,
            base.green,
            base.blue,
            base.white,
            ChannelCurves {
                r: TransferCurve::Table(vec![0.0, 0.25, 0.5, 0.75, 1.0]),
                g: TransferCurve::Gamma(2.2),
                b: TransferCurve::Srgb,
            },
        ),
        ..RenderConfig::default()
    };
    let bytes = config.encode_v3().unwrap();
    assert!(bytes.len() > 142);
    for len in 0..bytes.len() {
        assert!(
            RenderConfig::decode(&bytes[..len], BIG).is_err(),
            "truncated prefix of length {len} was accepted"
        );
    }
}

#[test]
fn unknown_curve_tag_is_rejected_after_valid_checksum() {
    let mut bytes = RenderConfig::default().encode_v3().unwrap();
    // First profile (source) begins after magic(4)+version(1)+header(28) and
    // its 32 chromaticity bytes; the first R-curve tag is at offset 65.
    assert_eq!(bytes[65], TransferCurve::Srgb.tag());
    bytes[65] = 0x7f; // unknown curve tag
    recompute_crc(&mut bytes);
    let err = RenderConfig::decode(&bytes, BIG).unwrap_err();
    assert!(matches!(err, ColorPipeError::Decode(_)), "got {err:?}");
    assert!(
        err.to_string().contains("unknown curve tag"),
        "unexpected error: {err}"
    );
}

#[test]
fn over_limit_table_count_fails_before_allocation() {
    let base = ColorProfile::srgb();
    let config = RenderConfig {
        source: ColorProfile::with_curves(
            base.red,
            base.green,
            base.blue,
            base.white,
            ChannelCurves {
                r: TransferCurve::Table(vec![0.0, 1.0]),
                g: TransferCurve::Linear,
                b: TransferCurve::Linear,
            },
        ),
        ..RenderConfig::default()
    };
    let mut bytes = config.encode_v3().unwrap();
    // Offset 65: R curve tag (4); offset 66..70: table count u32.
    assert_eq!(bytes[65], 4);
    assert_eq!(u32::from_le_bytes(bytes[66..70].try_into().unwrap()), 2);

    // Count far above the cap: must fail with ResourceLimit, before allocating.
    bytes[66..70].copy_from_slice(&u32::MAX.to_le_bytes());
    recompute_crc(&mut bytes);
    let err = RenderConfig::decode(&bytes, BIG).unwrap_err();
    assert!(
        matches!(
            err,
            ColorPipeError::ResourceLimit {
                resource: "curve table entries",
                ..
            }
        ),
        "expected table-entry resource limit, got {err:?}"
    );

    // A merely over-cap count (cap + 1) follows the same guard.
    let mut bytes = config.encode_v3().unwrap();
    bytes[66..70]
        .copy_from_slice(&(colorpipe::color::MAX_CURVE_TABLE_ENTRIES as u32 + 1).to_le_bytes());
    recompute_crc(&mut bytes);
    assert!(RenderConfig::decode(&bytes, BIG).is_err());

    // Count within the cap but the byte stream is truncated: Decode, still
    // before the entries allocation.
    let mut bytes = config.encode_v3().unwrap();
    bytes[66..70].copy_from_slice(&4096u32.to_le_bytes());
    recompute_crc(&mut bytes);
    let err = RenderConfig::decode(&bytes, BIG).unwrap_err();
    assert!(
        matches!(err, ColorPipeError::Decode(_)),
        "expected truncation decode error, got {err:?}"
    );
}

#[test]
fn out_of_range_table_entries_are_rejected() {
    let base = ColorProfile::srgb();
    let config = RenderConfig {
        source: ColorProfile::with_curves(
            base.red,
            base.green,
            base.blue,
            base.white,
            ChannelCurves {
                r: TransferCurve::Table(vec![0.0, 1.0]),
                g: TransferCurve::Linear,
                b: TransferCurve::Linear,
            },
        ),
        ..RenderConfig::default()
    };
    let mut bytes = config.encode_v3().unwrap();
    // Entry 0 at 70..74 = 0.0; entry 1 at 74..78 = 1.0 -> patch to 1.5.
    bytes[74..78].copy_from_slice(&1.5f32.to_le_bytes());
    recompute_crc(&mut bytes);
    let err = RenderConfig::decode(&bytes, BIG).unwrap_err();
    assert!(
        matches!(err, ColorPipeError::InvalidProfile(_)),
        "expected invalid profile, got {err:?}"
    );

    // Non-finite entry is also rejected.
    let mut bytes = config.encode_v3().unwrap();
    bytes[74..78].copy_from_slice(&f32::NAN.to_le_bytes());
    recompute_crc(&mut bytes);
    assert!(RenderConfig::decode(&bytes, BIG).is_err());
}

#[test]
fn config_byte_limit_still_precedes_v3_parsing() {
    let bytes = RenderConfig::default().encode_v3().unwrap();
    assert!(matches!(
        RenderConfig::decode(&bytes, 16),
        Err(ColorPipeError::ResourceLimit {
            resource: "config bytes",
            ..
        })
    ));
}

#[test]
fn v1_v2_still_read_under_original_semantics() {
    // v1 supplies historical D65 white and the fixed max_pixels default.
    let config = RenderConfig::default();
    let v1 = encode_v1_legacy(&config).unwrap();
    let decoded_v1 = RenderConfig::decode(&v1, 4096).unwrap();
    assert_eq!(decoded_v1.max_pixels, 64 * 1024 * 1024);
    assert_eq!(decoded_v1.source.white, colorpipe::color::WhitePoint::d65());
    assert_eq!(decoded_v1.source.curves.r, TransferCurve::Srgb);

    // v2 round trip keeps explicit white points and CRC validation.
    let v2 = config.encode_v2().unwrap();
    assert_eq!(v2[4], 2);
    let decoded_v2 = RenderConfig::decode(&v2, 4096).unwrap();
    assert_eq!(decoded_v2, config);
}
