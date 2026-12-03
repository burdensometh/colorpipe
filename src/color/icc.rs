//! Matrix/TRC type ICC input.
//!
//! This module parses the small, dependency-free subset of ICC needed for
//! matrix/TRC profiles: the 128-byte header, the tag table, `XYZ ` colorant
//! tags (`rXYZ`, `gXYZ`, `bXYZ`), the media white point (`wtpt`) and the
//! per-channel tone curves (`rTRC`, `gTRC`, `bTRC`) stored as `curv` or
//! `para` tag types.  It also contains a minimal writer used by tests and by
//! callers that want to synthesize an ICC profile.
//!
//! ICC matrix/TRC matrices map linear device RGB into the ICC PCS, which is
//! D50-referenced XYZ.  The parsed matrix is therefore carried verbatim on
//! [`crate::color::ColorProfile::matrix`] together with the D50 white point;
//! the existing Bradford path performs D50 -> working-white adaptation when
//! the profile enters a D65 workspace.

use crate::color::transfer::ParametricTrc;
use crate::color::{Chromaticity, ColorProfile, Matrix3, TransferFn, WhitePoint};
use crate::error::{ColorPipeError, Result};

const HEADER_LEN: usize = 128;
const TAG_TABLE_OFFSET: usize = 128;
const TAG_ENTRY_LEN: usize = 12;

const SIG_RXYZ: &[u8; 4] = b"rXYZ";
const SIG_GXYZ: &[u8; 4] = b"gXYZ";
const SIG_BXYZ: &[u8; 4] = b"bXYZ";
const SIG_WTPT: &[u8; 4] = b"wtpt";
const SIG_RTRC: &[u8; 4] = b"rTRC";
const SIG_GTRC: &[u8; 4] = b"gTRC";
const SIG_BTRC: &[u8; 4] = b"bTRC";

/// A parsed matrix/TRC ICC profile.
#[derive(Debug, Clone, PartialEq)]
pub struct IccProfile {
    /// Profile class signature from header offset 12 (e.g. `mntr`, `scnr`).
    pub profile_class: [u8; 4],
    /// Data color space signature from header offset 16 (e.g. `RGB `).
    pub data_color_space: [u8; 4],
    /// PCS signature from header offset 20 (matrix/TRC profiles use `XYZ `).
    pub pcs: [u8; 4],
    /// Profile major version from header offset 8.
    pub version_major: u8,
    /// RGB-linear -> PCS XYZ matrix.  Columns are the decoded `rXYZ`,
    /// `gXYZ`, `bXYZ` tag values.
    pub matrix: Matrix3,
    /// Media white point as xy chromaticity (from `wtpt`, falling back to the
    /// matrix column sum, then D50).
    pub white: WhitePoint,
    /// Raw `wtpt` XYZ (Y-normalized, typically `(0.9642, 1.0, 0.8249)`).
    pub white_xyz: [f64; 3],
    pub red_trc: IccTrc,
    pub green_trc: IccTrc,
    pub blue_trc: IccTrc,
}

/// A decoded ICC tone curve.  Evaluation runs in the encoded -> linear
/// direction (the same direction as [`TransferFn::decode`]).
#[derive(Debug, Clone, PartialEq)]
pub enum IccTrc {
    /// `curvType` with count 0 (identity).
    Identity,
    /// `curvType` with count 1: a scalar gamma exponent.
    Gamma(f64),
    /// `curvType` with two or more `u16` entries, normalized to `0..=1`.
    Table(Vec<f64>),
    /// `paraType` parametric curve (function types 0..=4).
    Parametric(ParametricTrc),
}

impl IccTrc {
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Identity => Ok(()),
            Self::Gamma(g) if g.is_finite() && (0.1..=10.0).contains(g) => Ok(()),
            Self::Gamma(g) => Err(ColorPipeError::InvalidProfile(format!(
                "ICC gamma {g} is outside the allowed 0.1..=10 range"
            ))),
            Self::Table(t) => {
                if t.len() < 2 {
                    return Err(ColorPipeError::InvalidProfile(
                        "ICC curve table must have at least two entries".into(),
                    ));
                }
                if t.iter().any(|v| !v.is_finite() || !(0.0..=1.0).contains(v)) {
                    return Err(ColorPipeError::InvalidProfile(
                        "ICC curve table entries must be finite and within 0..=1".into(),
                    ));
                }
                Ok(())
            }
            Self::Parametric(p) => p.validate(),
        }
    }

    /// Convert into the engine's transfer representation.
    pub fn to_transfer(&self) -> TransferFn {
        match self {
            Self::Identity => TransferFn::Linear,
            Self::Gamma(g) => TransferFn::Gamma(*g as f32),
            Self::Table(t) => TransferFn::Table(t.iter().map(|v| *v as f32).collect()),
            Self::Parametric(p) => TransferFn::Parametric(p.clone()),
        }
    }

    /// Evaluate encoded -> linear.
    pub fn decode(&self, x: f64) -> f64 {
        match self {
            Self::Identity => x,
            Self::Gamma(g) => x.powf(*g),
            Self::Table(t) => crate::color::transfer::table_decode(
                &t.iter().map(|v| *v as f32).collect::<Vec<f32>>(),
                x,
            ),
            Self::Parametric(p) => p.decode(x),
        }
    }
}

impl IccProfile {
    /// Parse and validate a matrix/TRC ICC profile from its raw bytes.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        parse_icc_impl(bytes)
    }

    /// Alias for [`IccProfile::parse`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::parse(bytes)
    }

    /// Semantic validation: finite, non-singular colorant matrix and in-range
    /// curves and white point.
    pub fn validate(&self) -> Result<()> {
        let det = self.matrix.determinant();
        if !det.is_finite() || det.abs() < 1.0e-12 {
            return Err(ColorPipeError::SingularMatrix);
        }
        self.white.validate("ICC white")?;
        self.red_trc.validate()?;
        self.green_trc.validate()?;
        self.blue_trc.validate()?;
        Ok(())
    }

    /// Convert the ICC profile into a [`ColorProfile`] that flows through the
    /// existing config and color-transform chain.  The exact matrix and all
    /// three TRCs are preserved.
    ///
    /// Matrix/TRC ICC matrices are referenced to the ICC PCS illuminant D50,
    /// so the resulting profile's white point is fixed to D50 and the existing
    /// Bradford path performs D50 -> workspace-white adaptation.  The raw
    /// `wtpt` tag remains available on [`IccProfile::white`] /
    /// [`IccProfile::white_xyz`] as media-white metadata.
    pub fn to_color_profile(&self) -> Result<ColorProfile> {
        self.validate()?;
        let chroma = |xyz: [f64; 3]| -> Result<Chromaticity> {
            let sum = xyz[0] + xyz[1] + xyz[2];
            if !sum.is_finite() || sum <= 0.0 || xyz[1] <= 0.0 {
                return Err(ColorPipeError::InvalidProfile(
                    "ICC colorant XYZ is outside the positive domain".into(),
                ));
            }
            Ok(Chromaticity::new(
                (xyz[0] / sum) as f32,
                (xyz[1] / sum) as f32,
            ))
        };
        let m = &self.matrix.m;
        let red = chroma([m[0][0], m[1][0], m[2][0]])?;
        let green = chroma([m[0][1], m[1][1], m[2][1]])?;
        let blue = chroma([m[0][2], m[1][2], m[2][2]])?;
        let shared = self.red_trc.to_transfer();
        let channels = if self.red_trc == self.green_trc && self.green_trc == self.blue_trc {
            None
        } else {
            Some([
                self.red_trc.to_transfer(),
                self.green_trc.to_transfer(),
                self.blue_trc.to_transfer(),
            ])
        };
        let profile = ColorProfile {
            red,
            green,
            blue,
            white: WhitePoint::d50(),
            transfer: shared,
            matrix: Some(self.matrix),
            channel_transfer: channels,
        };
        profile.validate()?;
        Ok(profile)
    }

    /// Consuming variant of [`IccProfile::to_color_profile`].
    pub fn into_color_profile(self) -> Result<ColorProfile> {
        self.to_color_profile()
    }

    /// Serialize back to a minimal matrix/TRC ICC byte profile.  Curves are
    /// written as `curv` (`Identity`/`Gamma`/`Table`) or `para` tags.
    pub fn to_icc_bytes(&self) -> Vec<u8> {
        write_icc(self)
    }

    /// Construct a D50 matrix/TRC ICC profile with one shared TRC for all
    /// channels (the common case).
    pub fn new(matrix: Matrix3, trc: IccTrc) -> Self {
        Self {
            profile_class: *b"mntr",
            data_color_space: *b"RGB ",
            pcs: *b"XYZ ",
            version_major: 4,
            matrix,
            white: WhitePoint::d50(),
            white_xyz: [0.9642, 1.0, 0.8249],
            red_trc: trc.clone(),
            green_trc: trc.clone(),
            blue_trc: trc,
        }
    }

    /// Construct a D50 matrix/TRC ICC profile with distinct per-channel TRCs.
    pub fn with_trcs(matrix: Matrix3, red: IccTrc, green: IccTrc, blue: IccTrc) -> Self {
        Self {
            profile_class: *b"mntr",
            data_color_space: *b"RGB ",
            pcs: *b"XYZ ",
            version_major: 4,
            matrix,
            white: WhitePoint::d50(),
            white_xyz: [0.9642, 1.0, 0.8249],
            red_trc: red,
            green_trc: green,
            blue_trc: blue,
        }
    }
}

/// Parse a matrix/TRC ICC profile and convert it directly to a [`ColorProfile`].
pub fn parse_icc_color_profile(bytes: &[u8]) -> Result<ColorProfile> {
    IccProfile::parse(bytes)?.to_color_profile()
}

/// Free-function alias for [`IccProfile::parse`].
pub fn parse_matrix_trc_icc(bytes: &[u8]) -> Result<IccProfile> {
    IccProfile::parse(bytes)
}

/// Short free-function alias for [`IccProfile::parse`].
pub fn parse_icc(bytes: &[u8]) -> Result<IccProfile> {
    IccProfile::parse(bytes)
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct TagEntry {
    sig: [u8; 4],
    offset: usize,
    size: usize,
}

fn decode_err(msg: impl Into<String>) -> ColorPipeError {
    ColorPipeError::Decode(msg.into())
}

fn be_u16(bytes: &[u8], at: usize) -> Result<u16> {
    let s = bytes
        .get(at..at + 2)
        .ok_or_else(|| decode_err("ICC field truncated"))?;
    Ok(u16::from_be_bytes([s[0], s[1]]))
}

fn be_u32(bytes: &[u8], at: usize) -> Result<u32> {
    let s = bytes
        .get(at..at + 4)
        .ok_or_else(|| decode_err("ICC field truncated"))?;
    Ok(u32::from_be_bytes(s.try_into().unwrap()))
}

fn s15_fixed16(bytes: &[u8]) -> f64 {
    let i = i32::from_be_bytes(bytes.try_into().unwrap());
    i as f64 / 65536.0
}

fn read_xyz_tag(bytes: &[u8], tag: &TagEntry) -> Result<[f64; 3]> {
    let start = tag.offset;
    let end = tag
        .offset
        .checked_add(tag.size)
        .ok_or_else(|| decode_err("ICC tag offset overflow"))?;
    let d = bytes
        .get(start..end)
        .ok_or_else(|| decode_err("ICC tag out of bounds"))?;
    if d.len() < 20 || &d[0..4] != b"XYZ " {
        return Err(decode_err("expected 'XYZ ' tag type"));
    }
    Ok([
        s15_fixed16(&d[8..12]),
        s15_fixed16(&d[12..16]),
        s15_fixed16(&d[16..20]),
    ])
}

fn read_trc_tag(bytes: &[u8], tag: &TagEntry) -> Result<IccTrc> {
    let end = tag
        .offset
        .checked_add(tag.size)
        .ok_or_else(|| decode_err("ICC tag offset overflow"))?;
    let d = bytes
        .get(tag.offset..end)
        .ok_or_else(|| decode_err("ICC TRC tag out of bounds"))?;
    if d.len() < 12 {
        return Err(decode_err("ICC TRC tag is truncated"));
    }
    match &d[0..4] {
        b"curv" => {
            let count = u32::from_be_bytes(d[8..12].try_into().unwrap()) as usize;
            match count {
                0 => Ok(IccTrc::Identity),
                1 => {
                    if d.len() < 14 {
                        return Err(decode_err("ICC curv gamma truncated"));
                    }
                    let raw = u16::from_be_bytes([d[12], d[13]]);
                    Ok(IccTrc::Gamma(raw as f64 / 256.0))
                }
                n => {
                    if n > 0x7fff {
                        return Err(decode_err("ICC curv table is implausibly large"));
                    }
                    let need = 12
                        + n.checked_mul(2)
                            .ok_or_else(|| decode_err("curv size overflow"))?;
                    if need > d.len() {
                        return Err(decode_err("ICC curv table data truncated"));
                    }
                    let mut table = Vec::with_capacity(n);
                    for i in 0..n {
                        let at = 12 + i * 2;
                        let raw = u16::from_be_bytes([d[at], d[at + 1]]);
                        table.push(raw as f64 / 65535.0);
                    }
                    Ok(IccTrc::Table(table))
                }
            }
        }
        b"para" => {
            let function = be_u16(d, 8)?;
            let n = ParametricTrc::param_count(function as u8).ok_or_else(|| {
                decode_err(format!("unsupported ICC para function type {function}"))
            })?;
            let need = 12
                + n.checked_mul(4)
                    .ok_or_else(|| decode_err("para size overflow"))?;
            if need > d.len() {
                return Err(decode_err("ICC para parameters truncated"));
            }
            let mut params = Vec::with_capacity(n);
            for i in 0..n {
                let at = 12 + i * 4;
                params.push(s15_fixed16(&d[at..at + 4]) as f32);
            }
            Ok(IccTrc::Parametric(ParametricTrc {
                function: function as u8,
                params,
            }))
        }
        sig => Err(decode_err(format!(
            "unsupported ICC TRC tag type '{}'",
            String::from_utf8_lossy(sig)
        ))),
    }
}

fn parse_tag_directory(bytes: &[u8]) -> Result<Vec<TagEntry>> {
    if bytes.len() < TAG_TABLE_OFFSET + 4 {
        return Err(decode_err(
            "ICC profile is shorter than the 128-byte header",
        ));
    }
    let count = be_u32(bytes, TAG_TABLE_OFFSET)? as usize;
    let table_end = TAG_TABLE_OFFSET
        .checked_add(4)
        .and_then(|v| v.checked_add(count.checked_mul(TAG_ENTRY_LEN)?))
        .ok_or_else(|| decode_err("ICC tag table size overflow"))?;
    if table_end > bytes.len() {
        return Err(decode_err("ICC tag table is truncated"));
    }
    let mut tags = Vec::with_capacity(count.min(1024));
    let mut pos = TAG_TABLE_OFFSET + 4;
    for _ in 0..count {
        let sig: [u8; 4] = bytes[pos..pos + 4].try_into().unwrap();
        let offset = be_u32(bytes, pos + 4)? as usize;
        let size = be_u32(bytes, pos + 8)? as usize;
        let end = offset
            .checked_add(size)
            .ok_or_else(|| decode_err("ICC tag offset overflow"))?;
        if end > bytes.len() {
            return Err(decode_err(format!(
                "ICC tag '{sig:?}' extends past end of profile"
            )));
        }
        tags.push(TagEntry { sig, offset, size });
        pos += TAG_ENTRY_LEN;
    }
    Ok(tags)
}

fn find_tag<'a>(tags: &'a [TagEntry], sig: &[u8; 4]) -> Option<&'a TagEntry> {
    tags.iter().find(|t| &t.sig == sig)
}

fn xyz_to_white(xyz: [f64; 3]) -> WhitePoint {
    let sum = xyz[0] + xyz[1] + xyz[2];
    if !sum.is_finite() || sum <= 0.0 || xyz[1] <= 0.0 {
        return WhitePoint::d50();
    }
    Chromaticity::new((xyz[0] / sum) as f32, (xyz[1] / sum) as f32)
}

fn parse_icc_impl(bytes: &[u8]) -> Result<IccProfile> {
    if bytes.len() < HEADER_LEN {
        return Err(decode_err("ICC profile is shorter than 128 bytes"));
    }
    let profile_class: [u8; 4] = bytes[12..16].try_into().unwrap();
    let data_color_space: [u8; 4] = bytes[16..20].try_into().unwrap();
    let pcs: [u8; 4] = bytes[20..24].try_into().unwrap();
    let version_major = bytes[8];
    let tags = parse_tag_directory(bytes)?;

    let colorant = |sig: &[u8; 4]| -> Result<[f64; 3]> {
        let tag = find_tag(&tags, sig).ok_or_else(|| {
            decode_err(format!(
                "ICC profile missing {} tag",
                std::str::from_utf8(sig).unwrap_or("?")
            ))
        })?;
        read_xyz_tag(bytes, tag)
    };
    let r = colorant(SIG_RXYZ)?;
    let g = colorant(SIG_GXYZ)?;
    let b = colorant(SIG_BXYZ)?;
    let matrix = Matrix3::new([[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]])?;

    let trc = |sig: &[u8; 4]| -> Result<IccTrc> {
        let tag = find_tag(&tags, sig).ok_or_else(|| {
            decode_err(format!(
                "ICC profile missing {} tag",
                std::str::from_utf8(sig).unwrap_or("?")
            ))
        })?;
        read_trc_tag(bytes, tag)
    };
    let red_trc = trc(SIG_RTRC)?;
    let green_trc = trc(SIG_GTRC)?;
    let blue_trc = trc(SIG_BTRC)?;

    let white_xyz = match find_tag(&tags, SIG_WTPT) {
        Some(tag) => read_xyz_tag(bytes, tag)?,
        None => [r[0] + g[0] + b[0], r[1] + g[1] + b[1], r[2] + g[2] + b[2]],
    };
    let white = xyz_to_white(white_xyz);

    let profile = IccProfile {
        profile_class,
        data_color_space,
        pcs,
        version_major,
        matrix,
        white,
        white_xyz,
        red_trc,
        green_trc,
        blue_trc,
    };
    profile.validate()?;
    Ok(profile)
}

// ---------------------------------------------------------------------------
// Minimal writer (matrix/TRC only)
// ---------------------------------------------------------------------------

fn push_u16be(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_be_bytes());
}
fn push_u32be(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_be_bytes());
}
fn push_s15fixed16(out: &mut Vec<u8>, v: f64) {
    let scaled = (v * 65536.0).round() as i32;
    out.extend_from_slice(&scaled.to_be_bytes());
}

fn write_trc(tag_type_data: &mut Vec<u8>, trc: &IccTrc) {
    match trc {
        IccTrc::Identity => {
            tag_type_data.extend_from_slice(b"curv");
            tag_type_data.extend_from_slice(&[0u8; 4]);
            push_u32be(tag_type_data, 0);
        }
        IccTrc::Gamma(g) => {
            tag_type_data.extend_from_slice(b"curv");
            tag_type_data.extend_from_slice(&[0u8; 4]);
            push_u32be(tag_type_data, 1);
            let raw = (g * 256.0).round().clamp(0.0, 65535.0) as u16;
            push_u16be(tag_type_data, raw);
        }
        IccTrc::Table(t) => {
            tag_type_data.extend_from_slice(b"curv");
            tag_type_data.extend_from_slice(&[0u8; 4]);
            push_u32be(tag_type_data, t.len() as u32);
            for v in t {
                let raw = (*v * 65535.0).round().clamp(0.0, 65535.0) as u16;
                push_u16be(tag_type_data, raw);
            }
        }
        IccTrc::Parametric(p) => {
            tag_type_data.extend_from_slice(b"para");
            tag_type_data.extend_from_slice(&[0u8; 4]);
            push_u16be(tag_type_data, p.function as u16);
            push_u16be(tag_type_data, 0);
            for v in &p.params {
                push_s15fixed16(tag_type_data, *v as f64);
            }
        }
    }
}

fn write_icc(icc: &IccProfile) -> Vec<u8> {
    // Build tag payloads first.
    let mut payloads: Vec<([u8; 4], Vec<u8>)> = Vec::new();
    let xyz_payload = |xyz: [f64; 3]| {
        let mut d = Vec::with_capacity(20);
        d.extend_from_slice(b"XYZ ");
        d.extend_from_slice(&[0u8; 4]);
        push_s15fixed16(&mut d, xyz[0]);
        push_s15fixed16(&mut d, xyz[1]);
        push_s15fixed16(&mut d, xyz[2]);
        d
    };
    let m = &icc.matrix.m;
    payloads.push((*SIG_RXYZ, xyz_payload([m[0][0], m[1][0], m[2][0]])));
    payloads.push((*SIG_GXYZ, xyz_payload([m[0][1], m[1][1], m[2][1]])));
    payloads.push((*SIG_BXYZ, xyz_payload([m[0][2], m[1][2], m[2][2]])));
    payloads.push((*SIG_WTPT, xyz_payload(icc.white_xyz)));
    let mut trc_r = Vec::new();
    write_trc(&mut trc_r, &icc.red_trc);
    let mut trc_g = Vec::new();
    write_trc(&mut trc_g, &icc.green_trc);
    let mut trc_b = Vec::new();
    write_trc(&mut trc_b, &icc.blue_trc);
    payloads.push((*SIG_RTRC, trc_r));
    payloads.push((*SIG_GTRC, trc_g));
    payloads.push((*SIG_BTRC, trc_b));

    let tag_count = payloads.len() as u32;
    let table_len = 4 + TAG_ENTRY_LEN * payloads.len();
    let mut data_offset = HEADER_LEN + table_len;
    // Pad each payload start to a 4-byte boundary.
    let mut entries: Vec<([u8; 4], u32, u32)> = Vec::new();
    let mut data = Vec::new();
    for (sig, payload) in &payloads {
        let pad = (4 - (data_offset % 4)) % 4;
        data_offset += pad;
        data.extend(std::iter::repeat_n(0u8, pad));
        let offset = data_offset;
        data.extend_from_slice(payload);
        data_offset += payload.len();
        entries.push((*sig, offset as u32, payload.len() as u32));
    }
    let total = HEADER_LEN + table_len + data.len();

    let mut out = vec![0u8; HEADER_LEN];
    out[0..4].copy_from_slice(&(total as u32).to_be_bytes());
    out[8] = icc.version_major;
    out[9] = 0x30; // minor 3 (BCD high nibble)
    out[12..16].copy_from_slice(&icc.profile_class);
    out[16..20].copy_from_slice(&icc.data_color_space);
    out[20..24].copy_from_slice(&icc.pcs);
    out[36..40].copy_from_slice(b"acsp");
    // PCS illuminant D50 at header offset 68 (XYZ s15Fixed16).
    let mut illum = Vec::new();
    push_s15fixed16(&mut illum, 0.9642);
    push_s15fixed16(&mut illum, 1.0);
    push_s15fixed16(&mut illum, 0.8249);
    out[68..80].copy_from_slice(&illum);

    let mut table = Vec::with_capacity(table_len);
    push_u32be(&mut table, tag_count);
    for (sig, offset, size) in &entries {
        table.extend_from_slice(sig);
        push_u32be(&mut table, *offset);
        push_u32be(&mut table, *size);
    }
    out.extend_from_slice(&table);
    out.extend_from_slice(&data);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Canonical D50-adapted sRGB colorant matrix from the standard sRGB ICC.
    fn srgb_d50_matrix() -> Matrix3 {
        Matrix3::new([
            [0.436_074_7, 0.385_064_9, 0.143_080_4],
            [0.222_504_5, 0.716_878_6, 0.060_616_9],
            [0.013_932_2, 0.097_104_5, 0.714_173_3],
        ])
        .unwrap()
    }

    fn srgb_parametric_trc() -> IccTrc {
        IccTrc::Parametric(ParametricTrc {
            function: 3,
            params: vec![2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045],
        })
    }

    #[test]
    fn parses_canonical_matrix_trc_icc() {
        let icc = IccProfile {
            profile_class: *b"mntr",
            data_color_space: *b"RGB ",
            pcs: *b"XYZ ",
            version_major: 4,
            matrix: srgb_d50_matrix(),
            white: WhitePoint::d50(),
            white_xyz: [0.9642, 1.0, 0.8249],
            red_trc: srgb_parametric_trc(),
            green_trc: srgb_parametric_trc(),
            blue_trc: srgb_parametric_trc(),
        };
        let bytes = icc.to_icc_bytes();
        let parsed = IccProfile::parse(&bytes).unwrap();
        // ICC XYZ tags are s15Fixed16, so the writer round-trip quantizes.
        for r in 0..3 {
            for c in 0..3 {
                assert!((parsed.matrix.m[r][c] - icc.matrix.m[r][c]).abs() < 2e-5);
            }
        }
        assert!(matches!(parsed.red_trc, IccTrc::Parametric(_)));
        if let (IccTrc::Parametric(a), IccTrc::Parametric(b)) = (&parsed.red_trc, &icc.red_trc) {
            assert_eq!(a.function, b.function);
            assert_eq!(a.params.len(), b.params.len());
            for (x, y) in a.params.iter().zip(&b.params) {
                assert!((x - y).abs() < 2e-5, "param {x} vs {y}");
            }
        }
        // The matrix maps white to approximately D50.
        let w = parsed.matrix.mul_vec([1.0, 1.0, 1.0]);
        assert!((w[1] - 1.0).abs() < 1e-5);
        assert!((w[0] - 0.9642).abs() < 2e-4);
    }

    #[test]
    fn curv_gamma_and_table_roundtrip() {
        let icc = IccProfile {
            profile_class: *b"scnr",
            data_color_space: *b"RGB ",
            pcs: *b"XYZ ",
            version_major: 2,
            matrix: Matrix3::IDENTITY,
            white: WhitePoint::d50(),
            white_xyz: [0.9642, 1.0, 0.8249],
            red_trc: IccTrc::Gamma(2.2),
            green_trc: IccTrc::Gamma(2.2),
            blue_trc: IccTrc::Gamma(2.2),
        };
        let bytes = icc.to_icc_bytes();
        let parsed = IccProfile::parse(&bytes).unwrap();
        assert!(matches!(parsed.red_trc, IccTrc::Gamma(g) if (g - 2.2).abs() < 1.0 / 256.0));

        let table: Vec<f64> = (0..64).map(|i| (i as f64 / 63.0).powf(2.2)).collect();
        let mut with_table = icc.clone();
        with_table.red_trc = IccTrc::Table(table.clone());
        with_table.green_trc = with_table.red_trc.clone();
        with_table.blue_trc = with_table.red_trc.clone();
        let bytes = with_table.to_icc_bytes();
        let parsed = IccProfile::parse(&bytes).unwrap();
        match &parsed.red_trc {
            IccTrc::Table(t) => assert_eq!(t.len(), 64),
            other => panic!("expected table, got {other:?}"),
        }
    }

    #[test]
    fn rejects_singular_matrix() {
        let singular = Matrix3::new([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]]).unwrap();
        let icc = IccProfile {
            profile_class: *b"mntr",
            data_color_space: *b"RGB ",
            pcs: *b"XYZ ",
            version_major: 4,
            matrix: singular,
            white: WhitePoint::d50(),
            white_xyz: [0.9642, 1.0, 0.8249],
            red_trc: IccTrc::Identity,
            green_trc: IccTrc::Identity,
            blue_trc: IccTrc::Identity,
        };
        assert!(matches!(
            icc.validate(),
            Err(ColorPipeError::SingularMatrix)
        ));
        let bytes = icc.to_icc_bytes();
        assert!(matches!(
            IccProfile::parse(&bytes),
            Err(ColorPipeError::SingularMatrix)
        ));
        assert!(parse_icc_color_profile(&bytes).is_err());
    }

    #[test]
    fn rejects_out_of_range_curves() {
        let bad_gamma = IccTrc::Gamma(0.0);
        assert!(bad_gamma.validate().is_err());
        let bad_gamma2 = IccTrc::Gamma(400.0);
        assert!(bad_gamma2.validate().is_err());
        let bad_table = IccTrc::Table(vec![0.0, 1.2]);
        assert!(bad_table.validate().is_err());
        let bad_para = IccTrc::Parametric(ParametricTrc {
            function: 0,
            params: vec![-1.0],
        });
        assert!(bad_para.validate().is_err());
    }

    #[test]
    fn truncated_and_garbage_bytes_are_decode_errors() {
        assert!(IccProfile::parse(&[]).is_err());
        assert!(IccProfile::parse(&vec![0u8; 200]).is_err());
        let mut good = IccProfile {
            profile_class: *b"mntr",
            data_color_space: *b"RGB ",
            pcs: *b"XYZ ",
            version_major: 4,
            matrix: srgb_d50_matrix(),
            white: WhitePoint::d50(),
            white_xyz: [0.9642, 1.0, 0.8249],
            red_trc: IccTrc::Identity,
            green_trc: IccTrc::Identity,
            blue_trc: IccTrc::Identity,
        }
        .to_icc_bytes();
        good.truncate(good.len() - 20);
        assert!(IccProfile::parse(&good).is_err());
    }

    #[test]
    fn color_profile_preserves_matrix_and_shared_curve() {
        let icc = IccProfile {
            profile_class: *b"mntr",
            data_color_space: *b"RGB ",
            pcs: *b"XYZ ",
            version_major: 4,
            matrix: srgb_d50_matrix(),
            white: WhitePoint::d50(),
            white_xyz: [0.9642, 1.0, 0.8249],
            red_trc: srgb_parametric_trc(),
            green_trc: srgb_parametric_trc(),
            blue_trc: srgb_parametric_trc(),
        };
        let profile = icc.to_color_profile().unwrap();
        assert_eq!(profile.matrix, Some(icc.matrix));
        assert!(profile.channel_transfer.is_none());
        assert!(matches!(profile.transfer, TransferFn::Parametric(_)));
        profile.validate().unwrap();
        // White through the explicit matrix is the D50 PCS white.
        let xyz = profile.rgb_to_xyz().unwrap().mul_vec([1.0, 1.0, 1.0]);
        assert!((xyz[1] - 1.0).abs() < 1e-5);
    }
}
