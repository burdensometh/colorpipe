//! End-to-end coverage for matrix/TRC ICC input: parsing raw ICC bytes,
//! config v3 round-trip, the color transform chain (including D50 -> D65
//! white adaptation), rejection of singular matrices / out-of-range curves,
//! and compatibility with v1/v2 configs and the sRGB / P3 entries.

use std::sync::Arc;

use colorpipe::color::{ColorProfile, GamutMap, Matrix3, WhitePoint};
use colorpipe::composite::{BlendMode, Layer};
use colorpipe::config::{encode_v1_legacy, Precision, RenderConfig};
use colorpipe::pixel::{AlphaMode, Image, Rgba};
use colorpipe::reference::{blur_whole_frame, max_abs_error};
use colorpipe::tile::{BoxBlur, FailureSchedule, IdentityKernel};
use colorpipe::ColorEngine;
use colorpipe::IccProfile;

// ---------------------------------------------------------------------------
// Minimal hand-rolled matrix/TRC ICC builder (big-endian, dependency-free).
// ---------------------------------------------------------------------------

fn f16(v: f64) -> [u8; 4] {
    ((v * 65536.0).round() as i32).to_be_bytes()
}

fn xyz_tag(x: f64, y: f64, z: f64) -> Vec<u8> {
    let mut d = Vec::new();
    d.extend_from_slice(b"XYZ ");
    d.extend_from_slice(&[0, 0, 0, 0]);
    d.extend_from_slice(&f16(x));
    d.extend_from_slice(&f16(y));
    d.extend_from_slice(&f16(z));
    d
}

fn curv_gamma_tag(gamma: f64) -> Vec<u8> {
    let mut d = Vec::new();
    d.extend_from_slice(b"curv");
    d.extend_from_slice(&[0, 0, 0, 0]);
    d.extend_from_slice(&1u32.to_be_bytes());
    let raw = (gamma * 256.0).round() as u16;
    d.extend_from_slice(&raw.to_be_bytes());
    d
}

fn curv_table_tag(table: &[f64]) -> Vec<u8> {
    let mut d = Vec::new();
    d.extend_from_slice(b"curv");
    d.extend_from_slice(&[0, 0, 0, 0]);
    d.extend_from_slice(&(table.len() as u32).to_be_bytes());
    for v in table {
        let raw = (*v * 65535.0).round().clamp(0.0, 65535.0) as u16;
        d.extend_from_slice(&raw.to_be_bytes());
    }
    d
}

fn para_srgb_tag() -> Vec<u8> {
    let mut d = Vec::new();
    d.extend_from_slice(b"para");
    d.extend_from_slice(&[0, 0, 0, 0]);
    d.extend_from_slice(&3u16.to_be_bytes()); // function type 3 (sRGB piecewise)
    d.extend_from_slice(&0u16.to_be_bytes()); // reserved
    for v in [2.4_f64, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045] {
        d.extend_from_slice(&f16(v));
    }
    d
}

/// Build a 7-tag matrix/TRC ICC.  The three TRC tags share one payload, which
/// the ICC format explicitly permits.
fn build_icc(matrix: [[f64; 3]; 3], trc: &[u8]) -> Vec<u8> {
    let blocks: Vec<Vec<u8>> = vec![
        xyz_tag(matrix[0][0], matrix[1][0], matrix[2][0]), // rXYZ columns
        xyz_tag(matrix[0][1], matrix[1][1], matrix[2][1]), // gXYZ
        xyz_tag(matrix[0][2], matrix[1][2], matrix[2][2]), // bXYZ
        xyz_tag(0.9642, 1.0, 0.8249),                      // wtpt (D50)
        trc.to_vec(),                                      // shared r/g/bTRC
    ];
    let single_sigs: [[u8; 4]; 4] = [*b"rXYZ", *b"gXYZ", *b"bXYZ", *b"wtpt"];
    let trc_sigs: [[u8; 4]; 3] = [*b"rTRC", *b"gTRC", *b"bTRC"];

    let tag_count = 7u32;
    let table_len = 4 + 12 * 7;
    let mut entries: Vec<([u8; 4], u32, u32)> = Vec::new();
    let mut data = Vec::new();
    let mut offset = 128 + table_len;
    for (i, block) in blocks.iter().enumerate() {
        let pad = (4 - offset % 4) % 4;
        offset += pad;
        data.extend(std::iter::repeat_n(0u8, pad));
        let off = offset as u32;
        data.extend_from_slice(block);
        offset += block.len();
        if i < 4 {
            entries.push((single_sigs[i], off, block.len() as u32));
        } else {
            for sig in trc_sigs {
                entries.push((sig, off, block.len() as u32));
            }
        }
    }

    let total = 128 + table_len + data.len();
    let mut out = vec![0u8; 128];
    out[0..4].copy_from_slice(&(total as u32).to_be_bytes());
    out[8] = 4;
    out[9] = 0x30;
    out[12..16].copy_from_slice(b"mntr");
    out[16..20].copy_from_slice(b"RGB ");
    out[20..24].copy_from_slice(b"XYZ ");
    out[36..40].copy_from_slice(b"acsp");
    out[68..72].copy_from_slice(&f16(0.9642));
    out[72..76].copy_from_slice(&f16(1.0));
    out[76..80].copy_from_slice(&f16(0.8249));

    let mut table = Vec::new();
    table.extend_from_slice(&tag_count.to_be_bytes());
    for (sig, offset, size) in &entries {
        table.extend_from_slice(sig);
        table.extend_from_slice(&offset.to_be_bytes());
        table.extend_from_slice(&size.to_be_bytes());
    }
    assert_eq!(table.len(), table_len);
    out.extend_from_slice(&table);
    out.extend_from_slice(&data);
    out
}

/// Canonical D50-adapted sRGB colorant matrix (standard sRGB ICC values).
fn srgb_d50_matrix() -> [[f64; 3]; 3] {
    [
        [0.4360747, 0.3850649, 0.1430804],
        [0.2225045, 0.7168786, 0.0606169],
        [0.0139322, 0.0971045, 0.7141733],
    ]
}

fn pattern(width: usize, height: usize) -> Image {
    let mut p = Vec::new();
    for y in 0..height {
        for x in 0..width {
            p.push(Rgba::new(
                ((x * 17 + y * 3) % 31) as f32 / 30.0,
                ((x * 5 + y * 11) % 29) as f32 / 28.0,
                ((x + y * 7) % 23) as f32 / 22.0,
                ((x * 2 + y * 3) % 10) as f32 / 9.0,
            ));
        }
    }
    Image::from_pixels(width, height, p).unwrap()
}

fn icc_config(icc_bytes: &[u8]) -> RenderConfig {
    let source = ColorProfile::from_icc(icc_bytes).unwrap();
    RenderConfig {
        source,
        working: ColorProfile::linear_srgb(),
        output: ColorProfile::srgb(),
        precision: Precision::U16,
        tile_width: 7,
        tile_height: 5,
        halo: 1,
        workers: 2,
        gamut_map: GamutMap::Clip,
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn parses_hand_built_matrix_trc_icc() {
    let icc = build_icc(srgb_d50_matrix(), &para_srgb_tag());
    let parsed = IccProfile::parse(&icc).expect("matrix/TRC ICC must parse");
    assert_eq!(parsed.profile_class, *b"mntr");
    assert_eq!(parsed.data_color_space, *b"RGB ");
    assert_eq!(parsed.pcs, *b"XYZ ");
    // Fixed-point decode is within quantization of the authored values.
    for r in 0..3 {
        for c in 0..3 {
            assert!((parsed.matrix.m[r][c] - srgb_d50_matrix()[r][c]).abs() < 2e-5);
        }
    }
    assert!(matches!(parsed.red_trc, colorpipe::IccTrc::Parametric(_)));
    // The white point is derived from the authored wtpt XYZ tag and is close
    // to the canonical D50 xy.
    assert!((parsed.white.x - WhitePoint::d50().x).abs() < 5e-4);
    assert!((parsed.white.y - WhitePoint::d50().y).abs() < 5e-4);

    // The crate-root re-export and the color::icc path both work.
    let via_color = colorpipe::color::icc::parse_matrix_trc_icc(&icc).unwrap();
    assert_eq!(via_color.matrix, parsed.matrix);
    let profile = ColorProfile::from_icc(&icc).unwrap();
    assert!(profile.matrix.is_some());
    profile.validate().unwrap();
}

#[test]
fn icc_config_round_trips_through_v3_byte_stable() {
    let icc = build_icc(srgb_d50_matrix(), &curv_gamma_tag(2.2));
    let config = icc_config(&icc);
    let encoded = config.encode_v3().unwrap();
    assert_eq!(encoded[4], 3);
    let decoded = RenderConfig::decode(&encoded, 1 << 20).unwrap();
    assert_eq!(decoded, config);
    // Re-encoding the decoded configuration yields identical bytes: the
    // color meaning is preserved across the config round trip.
    assert_eq!(decoded.encode_v3().unwrap(), encoded);

    // The canonical `encode` entry point is the v3 format too.
    assert_eq!(
        RenderConfig::decode(&config.encode().unwrap(), 1 << 20).unwrap(),
        config
    );
}

#[test]
fn round_tripped_icc_config_drives_identical_transforms() {
    let icc = build_icc(
        srgb_d50_matrix(),
        &curv_table_tag(
            &(0..=63)
                .map(|i| (i as f64 / 63.0).powf(2.2))
                .collect::<Vec<_>>(),
        ),
    );
    let config = icc_config(&icc);
    let decoded = RenderConfig::decode(&config.encode_v3().unwrap(), 1 << 20).unwrap();

    let image = pattern(19, 13);
    let engine_a = ColorEngine::new(config).unwrap();
    let engine_b = ColorEngine::new(decoded).unwrap();

    let wa = engine_a.convert_source_to_working(&image).unwrap();
    let wb = engine_b.convert_source_to_working(&image).unwrap();
    assert_eq!(wa, wb);

    let oa = engine_a.convert_working_to_output(&wa).unwrap();
    let ob = engine_b.convert_working_to_output(&wb).unwrap();
    assert_eq!(oa, ob);

    // Full tile + receipt + portable encode path still works with ICC config.
    let (rendered, receipt) = engine_a
        .render_kernel(&oa, Arc::new(IdentityKernel), FailureSchedule::default())
        .unwrap();
    assert_eq!(receipt.committed_tiles.len(), receipt.tile_count);
    let bytes = engine_a
        .encode(&rendered, colorpipe::codec::PortableFormat::Pam)
        .unwrap();
    let (decoded_img, _, precision) = colorpipe::codec::decode_portable(&bytes, 1 << 20).unwrap();
    assert_eq!(precision, Precision::U16);
    assert!(max_abs_error(&rendered, &decoded_img).unwrap() < 2e-5);
}

#[test]
fn d50_icc_entering_d65_working_keeps_white_adaptation() {
    // Canonical D50 sRGB matrix with the sRGB parametric TRC.  Encoded white
    // (1,1,1) decodes to linear white; the ICC matrix yields D50 XYZ, and the
    // chain must Bradford-adapt D50 -> the D65 linear-sRGB working space so
    // that white returns to (1,1,1) linear.
    let icc = build_icc(srgb_d50_matrix(), &para_srgb_tag());
    let config = icc_config(&icc);
    let engine = ColorEngine::new(config).unwrap();

    let image = Image::from_pixels(2, 1, vec![Rgba::WHITE, Rgba::new(0.5, 0.5, 0.5, 1.0)]).unwrap();
    let working = engine.convert_source_to_working(&image).unwrap();

    let white = working.get(0, 0).unwrap();
    for v in [white.r, white.g, white.b] {
        assert!((v - 1.0).abs() < 6e-3, "adapted white channel {v}");
    }
    // Mid-gray under the sRGB TRC: encoded 0.5 -> linear ~0.214; after the
    // D50->D65 adaptation the neutral stays essentially neutral.
    let gray = working.get(1, 0).unwrap();
    let spread = (gray.r - gray.b).abs().max((gray.g - gray.b).abs());
    assert!(spread < 2e-3, "gray not neutral after adaptation: {gray:?}");
    for v in [gray.r, gray.g, gray.b] {
        assert!((v - 0.2140).abs() < 4e-3, "linear gray {v}");
    }

    // The same invariant holds through the direct transform API in f64.
    let profile = ColorProfile::from_icc(&icc).unwrap();
    let tx = colorpipe::color::ColorTransform::new(profile, ColorProfile::linear_srgb()).unwrap();
    let out = tx.convert_encoded([1.0, 1.0, 1.0], GamutMap::Clip);
    for v in out {
        assert!((v - 1.0).abs() < 2e-3, "direct adapted white {out:?}");
    }
}

#[test]
fn singular_primary_matrix_is_rejected_at_every_entry() {
    let singular = [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]];
    let icc = build_icc(singular, &curv_gamma_tag(2.2));
    assert!(matches!(
        IccProfile::parse(&icc),
        Err(colorpipe::error::ColorPipeError::SingularMatrix)
    ));
    assert!(ColorProfile::from_icc(&icc).is_err());

    // A config carrying an explicit singular matrix is rejected by validate
    // and by engine construction.
    let bad = ColorProfile {
        matrix: Some(Matrix3::new(singular).unwrap()),
        white: WhitePoint::d50(),
        ..ColorProfile::srgb()
    };
    let config = RenderConfig {
        source: bad,
        ..Default::default()
    };
    assert!(matches!(
        config.validate(),
        Err(colorpipe::error::ColorPipeError::SingularMatrix)
    ));
    assert!(ColorEngine::new(config).is_err());
}

#[test]
fn out_of_range_curves_are_rejected() {
    // curv count=1 with gamma 0 (u8Fixed8 0x0000).
    let icc_zero_gamma = build_icc(srgb_d50_matrix(), &curv_gamma_tag(0.0));
    assert!(IccProfile::parse(&icc_zero_gamma).is_err());
    assert!(ColorProfile::from_icc(&icc_zero_gamma).is_err());

    // curv gamma far outside the house 0.1..=10 range (20.0 encodes fine in
    // u8Fixed8 but is rejected semantically).
    let icc_big_gamma = build_icc(srgb_d50_matrix(), &curv_gamma_tag(20.0));
    assert!(IccProfile::parse(&icc_big_gamma).is_err());

    // para type 0 with gamma 1000 via s15Fixed16.
    let mut para_bad = Vec::new();
    para_bad.extend_from_slice(b"para");
    para_bad.extend_from_slice(&[0, 0, 0, 0]);
    para_bad.extend_from_slice(&0u16.to_be_bytes());
    para_bad.extend_from_slice(&0u16.to_be_bytes());
    para_bad.extend_from_slice(&f16(1000.0));
    let icc_para_bad = build_icc(srgb_d50_matrix(), &para_bad);
    assert!(IccProfile::parse(&icc_para_bad).is_err());

    // Truncated profile is a decode error, not a panic.
    let good = build_icc(srgb_d50_matrix(), &para_srgb_tag());
    let mut truncated = good.clone();
    truncated.truncate(good.len() - 30);
    assert!(matches!(
        IccProfile::parse(&truncated),
        Err(colorpipe::error::ColorPipeError::Decode(_))
    ));
}

#[test]
fn v1_v2_configs_and_srgb_p3_entries_remain_compatible() {
    // A legacy v1 config round-trips, drives the engine, and its pixels match
    // the equivalent default (all-classic) configuration.
    let legacy = RenderConfig {
        tile_width: 11,
        tile_height: 9,
        halo: 2,
        workers: 1,
        precision: Precision::U16,
        ..Default::default()
    };
    let v1_bytes = encode_v1_legacy(&legacy).unwrap();
    let decoded_v1 = RenderConfig::decode(&v1_bytes, 4096).unwrap();
    assert_eq!(decoded_v1.max_pixels, 64 * 1024 * 1024);
    assert_eq!(decoded_v1.source.white, WhitePoint::d65());

    let image = pattern(17, 11);
    let engine_v1 = ColorEngine::new(decoded_v1).unwrap();
    let engine_default = ColorEngine::new(RenderConfig {
        tile_width: 11,
        tile_height: 9,
        halo: 2,
        workers: 1,
        precision: Precision::U16,
        ..Default::default()
    })
    .unwrap();
    let out_v1 = engine_v1.convert_source_to_working(&image).unwrap();
    let out_default = engine_default.convert_source_to_working(&image).unwrap();
    assert_eq!(out_v1, out_default);

    // v2 bytes still decode and re-emit as version 2.
    let v2 = legacy.encode_v2().unwrap();
    assert_eq!(v2[4], 2);
    let from_v2 = RenderConfig::decode(&v2, 4096).unwrap();
    assert_eq!(from_v2, legacy);
    assert_eq!(from_v2.encode_v2().unwrap(), v2);

    // sRGB transfer golden value: encoded 0.5 -> linear ~0.21404.
    let srgb_tx =
        colorpipe::color::ColorTransform::new(ColorProfile::srgb(), ColorProfile::linear_srgb())
            .unwrap();
    let lin = srgb_tx.convert_encoded([0.5, 0.5, 0.5], GamutMap::Clip);
    for v in lin {
        assert!((v - 0.214040).abs() < 1e-5, "srgb 0.5 -> {v}");
    }

    // P3 entry converts through the same chain and stays invertible with sRGB.
    let p3_to_srgb =
        colorpipe::color::ColorTransform::new(ColorProfile::display_p3(), ColorProfile::srgb())
            .unwrap();
    let srgb_to_p3 =
        colorpipe::color::ColorTransform::new(ColorProfile::srgb(), ColorProfile::display_p3())
            .unwrap();
    let v = [0.2, 0.4, 0.7];
    let round = p3_to_srgb.convert_encoded(
        srgb_to_p3.convert_encoded(v, GamutMap::Clip),
        GamutMap::Clip,
    );
    for i in 0..3 {
        assert!((round[i] - v[i]).abs() < 1e-6);
    }

    // Tiled blur still matches the scalar whole-frame reference on the ICC
    // config's tile parameters (regression for the shared engine path).
    let config = RenderConfig {
        tile_width: 7,
        tile_height: 5,
        halo: 2,
        workers: 3,
        ..Default::default()
    };
    let engine = ColorEngine::new(config).unwrap();
    let (tiled, _) = engine
        .render_kernel(
            &image,
            Arc::new(BoxBlur { radius: 2 }),
            FailureSchedule::default(),
        )
        .unwrap();
    let full = blur_whole_frame(&image, 2, colorpipe::tile::BorderMode::Clamp).unwrap();
    assert!(max_abs_error(&tiled, &full).unwrap() < 1e-6);

    // Alpha handling is unchanged for ICC source profiles too.
    let icc = build_icc(srgb_d50_matrix(), &curv_gamma_tag(2.2));
    let mut cfg = icc_config(&icc);
    cfg.alpha_mode = AlphaMode::Straight;
    let engine = ColorEngine::new(cfg).unwrap();
    let img = Image::from_pixels(1, 1, vec![Rgba::new(0.5, 0.5, 0.5, 0.5)]).unwrap();
    let out = engine.convert_source_to_working(&img).unwrap();
    assert_eq!(out.get(0, 0).unwrap().a, 0.5);
}

#[test]
fn icc_profile_works_as_composite_layer_and_as_output() {
    // ICC profile as a composite layer profile (matrix + table TRC).
    let icc = build_icc(
        srgb_d50_matrix(),
        &curv_table_tag(
            &(0..=255)
                .map(|i| (i as f64 / 255.0).powf(2.2))
                .collect::<Vec<_>>(),
        ),
    );
    let icc_profile = ColorProfile::from_icc(&icc).unwrap();

    let fg = Image::from_pixels(2, 2, vec![Rgba::WHITE; 4]).unwrap();
    let bg = Image::new(4, 4, Rgba::new(0.1, 0.2, 0.3, 1.0)).unwrap();
    let layers = vec![
        Layer {
            image: bg,
            profile: ColorProfile::srgb(),
            alpha_mode: AlphaMode::Straight,
            opacity: 1.0,
            blend: BlendMode::Normal,
            offset_x: 0,
            offset_y: 0,
        },
        Layer {
            image: fg,
            profile: icc_profile.clone(),
            alpha_mode: AlphaMode::Straight,
            opacity: 0.75,
            blend: BlendMode::Screen,
            offset_x: 1,
            offset_y: 1,
        },
    ];
    let config = RenderConfig {
        tile_width: 4,
        tile_height: 4,
        workers: 1,
        ..Default::default()
    };
    let engine = ColorEngine::new(config).unwrap();
    let composed = engine.composite(4, 4, &layers).unwrap();
    assert_eq!(composed.width(), 4);

    // ICC profile as the OUTPUT profile: the table TRC inverse (encode path)
    // must run and the whole engine pipeline plus config round-trip succeed.
    let out_config = RenderConfig {
        source: ColorProfile::srgb(),
        working: ColorProfile::linear_srgb(),
        output: icc_profile,
        precision: Precision::U16,
        ..Default::default()
    };
    let bytes = out_config.encode_v3().unwrap();
    let decoded = RenderConfig::decode(&bytes, 1 << 20).unwrap();
    assert_eq!(decoded, out_config);
    let engine_out = ColorEngine::new(decoded).unwrap();
    let image = pattern(8, 8);
    let working = engine_out.convert_source_to_working(&image).unwrap();
    let output = engine_out.convert_working_to_output(&working).unwrap();
    assert_eq!(output.width(), 8);
    for p in output.pixels() {
        assert![p.r.is_finite() && p.g.is_finite() && p.b.is_finite()];
        assert!(p.r >= 0.0 && p.r <= 1.0 && p.g >= 0.0 && p.g <= 1.0 && p.b >= 0.0 && p.b <= 1.0);
    }
}

#[test]
fn icc_builder_api_and_real_world_fixture_shapes() {
    // The library's own builder/parser round trip (programmatic API).
    let matrix = Matrix3::new(srgb_d50_matrix()).unwrap();
    let icc = IccProfile::new(matrix, colorpipe::IccTrc::Gamma(1.8));
    let bytes = icc.to_icc_bytes();
    let parsed = colorpipe::icc::parse_icc(&bytes).unwrap();
    assert!(matches!(parsed.red_trc, colorpipe::IccTrc::Gamma(_)));
    let profile = colorpipe::color::parse_icc_color_profile(&bytes).unwrap();
    assert_eq!(profile.white, WhitePoint::d50());

    // A para type-1 (CIE) curve is accepted and evaluates as x^gamma.
    use colorpipe::ParametricTrc;
    let para1 = IccProfile::new(
        Matrix3::new(srgb_d50_matrix()).unwrap(),
        colorpipe::IccTrc::Parametric(ParametricTrc {
            function: 1,
            params: vec![2.2, 1.0, 0.0],
        }),
    );
    let p = para1.to_color_profile().unwrap();
    assert!(p.validate().is_ok());
    let tf = &p.transfer;
    assert!((tf.decode(0.5) - 0.5f64.powf(2.2)).abs() < 1e-6);

    // Empty / tiny inputs are decode errors, never panics.
    assert!(colorpipe::icc::parse_icc(&[]).is_err());
    assert!(colorpipe::icc::parse_icc(&[0u8; 130]).is_err());
}
