use crate::color::{Chromaticity, ColorProfile, GamutMap, Matrix3, TransferFn, WhitePoint};
use crate::error::{ColorPipeError, Result};
use crate::pixel::AlphaMode;
use crate::tile::BorderMode;

pub const CONFIG_MAGIC: &[u8; 4] = b"CPCF";
pub const CURRENT_VERSION: u8 = 2;
/// Configuration version carrying matrix/TRC ICC profile records.
pub const CURRENT_VERSION_V3: u8 = 3;

const PROFILE_KIND_CLASSIC: u8 = 0;
const PROFILE_KIND_MATRIX_TRC: u8 = 1;
const TRC_BLOCK_SHARED: u8 = 0;
const TRC_BLOCK_CHANNELS: u8 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    U8,
    U16,
    F32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RenderConfig {
    pub source: ColorProfile,
    pub working: ColorProfile,
    pub output: ColorProfile,
    pub alpha_mode: AlphaMode,
    pub precision: Precision,
    pub gamut_map: GamutMap,
    pub tile_width: usize,
    pub tile_height: usize,
    pub halo: usize,
    pub workers: usize,
    pub border: BorderMode,
    pub max_pixels: usize,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            source: ColorProfile::srgb(),
            working: ColorProfile::linear_srgb(),
            output: ColorProfile::srgb(),
            alpha_mode: AlphaMode::Straight,
            precision: Precision::U8,
            gamut_map: GamutMap::Clip,
            tile_width: 64,
            tile_height: 64,
            halo: 0,
            workers: 1,
            border: BorderMode::Clamp,
            max_pixels: 64 * 1024 * 1024,
        }
    }
}

impl RenderConfig {
    pub fn validate(&self) -> Result<()> {
        self.source.validate()?;
        self.working.validate()?;
        self.output.validate()?;
        if self.tile_width == 0 || self.tile_height == 0 {
            return Err(ColorPipeError::InvalidConfig("tile dimensions must be non-zero".into()));
        }
        if self.workers == 0 {
            return Err(ColorPipeError::InvalidConfig("workers must be non-zero".into()));
        }
        if self.halo > self.tile_width.max(self.tile_height) * 4 {
            return Err(ColorPipeError::InvalidConfig("halo is unreasonably large for the tile".into()));
        }
        if self.max_pixels == 0 {
            return Err(ColorPipeError::InvalidConfig("max_pixels must be non-zero".into()));
        }
        Ok(())
    }

    pub fn encode_v2(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(CONFIG_MAGIC);
        out.push(CURRENT_VERSION);
        out.push(self.alpha_mode.tag());
        out.push(match self.precision { Precision::U8 => 1, Precision::U16 => 2, Precision::F32 => 3 });
        out.push(self.gamut_map.tag());
        write_u32(&mut out, self.tile_width)?;
        write_u32(&mut out, self.tile_height)?;
        write_u32(&mut out, self.halo)?;
        write_u32(&mut out, self.workers)?;
        write_u64(&mut out, self.max_pixels)?;
        out.push(self.border.tag());
        encode_profile_v2(&mut out, &self.source)?;
        encode_profile_v2(&mut out, &self.working)?;
        encode_profile_v2(&mut out, &self.output)?;
        let checksum = crc32(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        Ok(out)
    }

    /// Encode the current configuration format (version 3), which can carry
    /// matrix/TRC ICC profiles with explicit matrices and sampled/parametric
    /// curves.  Classic profiles use the same 37-byte body as v2.
    pub fn encode_v3(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let mut out = Vec::with_capacity(512);
        out.extend_from_slice(CONFIG_MAGIC);
        out.push(CURRENT_VERSION_V3);
        out.push(self.alpha_mode.tag());
        out.push(match self.precision { Precision::U8 => 1, Precision::U16 => 2, Precision::F32 => 3 });
        out.push(self.gamut_map.tag());
        write_u32(&mut out, self.tile_width)?;
        write_u32(&mut out, self.tile_height)?;
        write_u32(&mut out, self.halo)?;
        write_u32(&mut out, self.workers)?;
        write_u64(&mut out, self.max_pixels)?;
        out.push(self.border.tag());
        encode_profile_v3(&mut out, &self.source)?;
        encode_profile_v3(&mut out, &self.working)?;
        encode_profile_v3(&mut out, &self.output)?;
        let checksum = crc32(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        Ok(out)
    }

    /// Canonical encoder: writes version 3 so every supported profile
    /// (including matrix/TRC ICC input) round-trips exactly.
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.encode_v3()
    }

    pub fn decode(bytes: &[u8], max_bytes: usize) -> Result<Self> {
        if bytes.len() > max_bytes {
            return Err(ColorPipeError::ResourceLimit { resource: "config bytes", limit: max_bytes, requested: bytes.len() });
        }
        if bytes.len() < 12 || &bytes[..4] != CONFIG_MAGIC {
            return Err(ColorPipeError::Decode("missing ColorPipe config magic".into()));
        }
        let version = bytes[4];
        match version {
            1 => decode_v1(bytes),
            2 => decode_v2(bytes),
            3 => decode_v3(bytes),
            other => Err(ColorPipeError::Decode(format!("unsupported config version {other}"))),
        }
    }
}

fn decode_v2(bytes: &[u8]) -> Result<RenderConfig> {
    if bytes.len() < 4 + 4 + 4 * 4 + 8 + 1 + 3 * 37 + 4 {
        return Err(ColorPipeError::Decode("truncated v2 config".into()));
    }
    let payload_end = bytes.len() - 4;
    let expected = u32::from_le_bytes(bytes[payload_end..].try_into().unwrap());
    if crc32(&bytes[..payload_end]) != expected {
        return Err(ColorPipeError::Decode("config checksum mismatch".into()));
    }
    let mut c = Cursor::new(&bytes[5..payload_end]);
    let alpha_mode = AlphaMode::from_tag(c.u8()?)?;
    let precision = match c.u8()? {
        1 => Precision::U8,
        2 => Precision::U16,
        3 => Precision::F32,
        v => return Err(ColorPipeError::Decode(format!("invalid precision tag {v}"))),
    };
    let gamut_map = GamutMap::from_tag(c.u8()?)?;
    let tile_width = c.u32()? as usize;
    let tile_height = c.u32()? as usize;
    let halo = c.u32()? as usize;
    let workers = c.u32()? as usize;
    let max_pixels = c.u64()? as usize;
    let border = BorderMode::from_tag(c.u8()?)?;
    let source = decode_profile(&mut c, false)?;
    let working = decode_profile(&mut c, false)?;
    let output = decode_profile(&mut c, false)?;
    if !c.is_empty() {
        return Err(ColorPipeError::Decode("trailing bytes in v2 config".into()));
    }
    let cfg = RenderConfig { source, working, output, alpha_mode, precision, gamut_map, tile_width, tile_height, halo, workers, border, max_pixels };
    cfg.validate()?;
    Ok(cfg)
}

/// Version one omitted white points and always interpreted primaries as D65.
pub fn encode_v1_legacy(config: &RenderConfig) -> Result<Vec<u8>> {
    config.validate()?;
    for profile in [&config.source, &config.working, &config.output] {
        if !is_legacy_classic(profile) {
            return Err(ColorPipeError::Encode(
                "v1 legacy config records cannot carry matrix/TRC ICC profiles; use encode_v3".into(),
            ));
        }
    }
    let mut out = Vec::new();
    out.extend_from_slice(CONFIG_MAGIC);
    out.push(1);
    out.push(config.alpha_mode.tag());
    out.push(match config.precision { Precision::U8 => 1, Precision::U16 => 2, Precision::F32 => 3 });
    out.push(config.gamut_map.tag());
    write_u32(&mut out, config.tile_width)?;
    write_u32(&mut out, config.tile_height)?;
    write_u32(&mut out, config.halo)?;
    write_u32(&mut out, config.workers)?;
    out.push(config.border.tag());
    encode_profile_v1(&mut out, &config.source);
    encode_profile_v1(&mut out, &config.working);
    encode_profile_v1(&mut out, &config.output);
    let checksum = crc32(&out);
    out.extend_from_slice(&checksum.to_le_bytes());
    Ok(out)
}

fn decode_v1(bytes: &[u8]) -> Result<RenderConfig> {
    if bytes.len() < 5 + 3 + 16 + 1 + 3 * 29 + 4 {
        return Err(ColorPipeError::Decode("truncated v1 config".into()));
    }
    let payload_end = bytes.len() - 4;
    let expected = u32::from_le_bytes(bytes[payload_end..].try_into().unwrap());
    if crc32(&bytes[..payload_end]) != expected {
        return Err(ColorPipeError::Decode("legacy config checksum mismatch".into()));
    }
    let mut c = Cursor::new(&bytes[5..payload_end]);
    let alpha_mode = AlphaMode::from_tag(c.u8()?)?;
    let precision = match c.u8()? { 1 => Precision::U8, 2 => Precision::U16, 3 => Precision::F32, v => return Err(ColorPipeError::Decode(format!("invalid precision tag {v}"))) };
    let gamut_map = GamutMap::from_tag(c.u8()?)?;
    let tile_width = c.u32()? as usize;
    let tile_height = c.u32()? as usize;
    let halo = c.u32()? as usize;
    let workers = c.u32()? as usize;
    let border = BorderMode::from_tag(c.u8()?)?;
    let source = decode_profile(&mut c, true)?;
    let working = decode_profile(&mut c, true)?;
    let output = decode_profile(&mut c, true)?;
    if !c.is_empty() { return Err(ColorPipeError::Decode("trailing bytes in v1 config".into())); }
    let cfg = RenderConfig { source, working, output, alpha_mode, precision, gamut_map, tile_width, tile_height, halo, workers, border, max_pixels: 64 * 1024 * 1024 };
    cfg.validate()?;
    Ok(cfg)
}

/// Whether a profile fits the fixed legacy profile record used by v1/v2 configs
/// (chromaticities + one of the four scalar transfers, no explicit matrix or
/// per-channel curves).
fn is_legacy_classic(profile: &ColorProfile) -> bool {
    profile.matrix.is_none()
        && profile.channel_transfer.is_none()
        && matches!(
            profile.transfer,
            TransferFn::Linear | TransferFn::Srgb | TransferFn::Gamma(_) | TransferFn::Rec709
        )
}

fn encode_profile_v2(out: &mut Vec<u8>, profile: &ColorProfile) -> Result<()> {
    profile.validate()?;
    if !is_legacy_classic(profile) {
        return Err(ColorPipeError::Encode(
            "v2 config profile records cannot carry an explicit ICC matrix or sampled/parametric TRC; use encode_v3".into(),
        ));
    }
    out.push(profile.transfer.tag());
    out.extend_from_slice(&profile.transfer.gamma().to_le_bytes());
    for p in [profile.red, profile.green, profile.blue] {
        out.extend_from_slice(&p.x.to_le_bytes());
        out.extend_from_slice(&p.y.to_le_bytes());
    }
    out.extend_from_slice(&profile.white.x.to_le_bytes());
    out.extend_from_slice(&profile.white.y.to_le_bytes());
    Ok(())
}

fn encode_profile_v1(out: &mut Vec<u8>, profile: &ColorProfile) {
    out.push(profile.transfer.tag());
    out.extend_from_slice(&profile.transfer.gamma().to_le_bytes());
    for p in [profile.red, profile.green, profile.blue] {
        out.extend_from_slice(&p.x.to_le_bytes());
        out.extend_from_slice(&p.y.to_le_bytes());
    }
}

fn decode_profile(c: &mut Cursor<'_>, legacy: bool) -> Result<ColorProfile> {
    let transfer = TransferFn::from_tag(c.u8()?, c.f32()?)?;
    let red = Chromaticity::new(c.f32()?, c.f32()?);
    let green = Chromaticity::new(c.f32()?, c.f32()?);
    let blue = Chromaticity::new(c.f32()?, c.f32()?);
    let white = if legacy { WhitePoint::d65() } else { Chromaticity::new(c.f32()?, c.f32()?) };
    let profile = ColorProfile { red, green, blue, white, transfer, matrix: None, channel_transfer: None };
    profile.validate()?;
    Ok(profile)
}

// ---------------------------------------------------------------------------
// Version 3: kind-tagged profile records with full matrix/TRC fidelity.
// ---------------------------------------------------------------------------

fn decode_v3(bytes: &[u8]) -> Result<RenderConfig> {
    if bytes.len() < 4 + 1 + 4 {
        return Err(ColorPipeError::Decode("truncated v3 config".into()));
    }
    let payload_end = bytes.len() - 4;
    let expected = u32::from_le_bytes(bytes[payload_end..].try_into().unwrap());
    if crc32(&bytes[..payload_end]) != expected {
        return Err(ColorPipeError::Decode("config checksum mismatch".into()));
    }
    let mut c = Cursor::new(&bytes[5..payload_end]);
    let alpha_mode = AlphaMode::from_tag(c.u8()?)?;
    let precision = match c.u8()? {
        1 => Precision::U8,
        2 => Precision::U16,
        3 => Precision::F32,
        v => return Err(ColorPipeError::Decode(format!("invalid precision tag {v}"))),
    };
    let gamut_map = GamutMap::from_tag(c.u8()?)?;
    let tile_width = c.u32()? as usize;
    let tile_height = c.u32()? as usize;
    let halo = c.u32()? as usize;
    let workers = c.u32()? as usize;
    let max_pixels = c.u64()? as usize;
    let border = BorderMode::from_tag(c.u8()?)?;
    let source = decode_profile_v3(&mut c)?;
    let working = decode_profile_v3(&mut c)?;
    let output = decode_profile_v3(&mut c)?;
    if !c.is_empty() {
        return Err(ColorPipeError::Decode("trailing bytes in v3 config".into()));
    }
    let cfg = RenderConfig { source, working, output, alpha_mode, precision, gamut_map, tile_width, tile_height, halo, workers, border, max_pixels };
    cfg.validate()?;
    Ok(cfg)
}

fn encode_profile_v3(out: &mut Vec<u8>, profile: &ColorProfile) -> Result<()> {
    profile.validate()?;
    if is_legacy_classic(profile) {
        out.push(PROFILE_KIND_CLASSIC);
        encode_classic_body(out, profile);
        return Ok(());
    }
    out.push(PROFILE_KIND_MATRIX_TRC);
    for p in [profile.red, profile.green, profile.blue] {
        out.extend_from_slice(&p.x.to_le_bytes());
        out.extend_from_slice(&p.y.to_le_bytes());
    }
    out.extend_from_slice(&profile.white.x.to_le_bytes());
    out.extend_from_slice(&profile.white.y.to_le_bytes());
    match &profile.matrix {
        Some(matrix) => {
            out.push(1);
            for row in matrix.m {
                for value in row {
                    out.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        None => out.push(0),
    }
    match &profile.channel_transfer {
        None => {
            out.push(TRC_BLOCK_SHARED);
            encode_transfer_v3(out, &profile.transfer)?;
        }
        Some(channels) => {
            out.push(TRC_BLOCK_CHANNELS);
            for curve in channels {
                encode_transfer_v3(out, curve)?;
            }
        }
    }
    Ok(())
}

/// The v2 profile body: transfer tag + gamma f32 + six chromaticity f32 pairs
/// + white f32 pair (37 bytes).
fn encode_classic_body(out: &mut Vec<u8>, profile: &ColorProfile) {
    out.push(profile.transfer.tag());
    out.extend_from_slice(&profile.transfer.gamma().to_le_bytes());
    for p in [profile.red, profile.green, profile.blue] {
        out.extend_from_slice(&p.x.to_le_bytes());
        out.extend_from_slice(&p.y.to_le_bytes());
    }
    out.extend_from_slice(&profile.white.x.to_le_bytes());
    out.extend_from_slice(&profile.white.y.to_le_bytes());
}

fn encode_transfer_v3(out: &mut Vec<u8>, transfer: &TransferFn) -> Result<()> {
    transfer.validate_curve()?;
    out.push(transfer.tag());
    match transfer {
        TransferFn::Linear | TransferFn::Srgb | TransferFn::Rec709 => {}
        TransferFn::Gamma(g) => out.extend_from_slice(&g.to_le_bytes()),
        TransferFn::Table(values) => {
            write_u32(out, values.len())?;
            for value in values {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        TransferFn::Parametric(curve) => {
            out.push(curve.function);
            write_u32(out, curve.params.len())?;
            for value in &curve.params {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    Ok(())
}

fn decode_transfer_v3(c: &mut Cursor<'_>) -> Result<TransferFn> {
    let tag = c.u8()?;
    match tag {
        0 => Ok(TransferFn::Linear),
        1 => Ok(TransferFn::Srgb),
        2 => TransferFn::from_tag(2, c.f32()?),
        3 => Ok(TransferFn::Rec709),
        4 => {
            let n = c.u32()? as usize;
            let values = c.f32_vec(n)?;
            let transfer = TransferFn::Table(values);
            transfer.validate_curve()?;
            Ok(transfer)
        }
        5 => {
            let function = c.u8()?;
            let n = c.u32()? as usize;
            let params = c.f32_vec(n)?;
            let curve = crate::color::ParametricTrc { function, params };
            curve.validate()?;
            Ok(TransferFn::Parametric(curve))
        }
        v => Err(ColorPipeError::Decode(format!("invalid v3 transfer tag {v}"))),
    }
}

fn decode_profile_v3(c: &mut Cursor<'_>) -> Result<ColorProfile> {
    let kind = c.u8()?;
    match kind {
        PROFILE_KIND_CLASSIC => {
            let transfer = TransferFn::from_tag(c.u8()?, c.f32()?)?;
            let red = Chromaticity::new(c.f32()?, c.f32()?);
            let green = Chromaticity::new(c.f32()?, c.f32()?);
            let blue = Chromaticity::new(c.f32()?, c.f32()?);
            let white = Chromaticity::new(c.f32()?, c.f32()?);
            let profile = ColorProfile { red, green, blue, white, transfer, matrix: None, channel_transfer: None };
            profile.validate()?;
            Ok(profile)
        }
        PROFILE_KIND_MATRIX_TRC => {
            let red = Chromaticity::new(c.f32()?, c.f32()?);
            let green = Chromaticity::new(c.f32()?, c.f32()?);
            let blue = Chromaticity::new(c.f32()?, c.f32()?);
            let white = Chromaticity::new(c.f32()?, c.f32()?);
            let matrix = match c.u8()? {
                0 => None,
                1 => {
                    let mut m = [[0.0f64; 3]; 3];
                    for row in &mut m {
                        for value in row.iter_mut() {
                            *value = c.f64()?;
                        }
                    }
                    Some(Matrix3::new(m)?)
                }
                v => return Err(ColorPipeError::Decode(format!("invalid v3 matrix presence tag {v}"))),
            };
            let trc_block = c.u8()?;
            match trc_block {
                TRC_BLOCK_SHARED => {
                    let transfer = decode_transfer_v3(c)?;
                    let profile = ColorProfile { red, green, blue, white, transfer, matrix, channel_transfer: None };
                    profile.validate()?;
                    Ok(profile)
                }
                TRC_BLOCK_CHANNELS => {
                    let r = decode_transfer_v3(c)?;
                    let g = decode_transfer_v3(c)?;
                    let b = decode_transfer_v3(c)?;
                    // The shared `transfer` field mirrors the red channel,
                    // matching `IccProfile::to_color_profile`.
                    let transfer = r.clone();
                    let channel_transfer = Some([r, g, b]);
                    let profile = ColorProfile { red, green, blue, white, transfer, matrix, channel_transfer };
                    profile.validate()?;
                    Ok(profile)
                }
                v => Err(ColorPipeError::Decode(format!("invalid v3 TRC block tag {v}"))),
            }
        }
        v => Err(ColorPipeError::Decode(format!("invalid v3 profile kind {v}"))),
    }
}

fn write_u32(out: &mut Vec<u8>, value: usize) -> Result<()> {
    let value = u32::try_from(value).map_err(|_| ColorPipeError::Encode("value exceeds u32".into()))?;
    out.extend_from_slice(&value.to_le_bytes());
    Ok(())
}

fn write_u64(out: &mut Vec<u8>, value: usize) -> Result<()> {
    let value = u64::try_from(value).map_err(|_| ColorPipeError::Encode("value exceeds u64".into()))?;
    out.extend_from_slice(&value.to_le_bytes());
    Ok(())
}

struct Cursor<'a> { bytes: &'a [u8], pos: usize }
impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self { Self { bytes, pos: 0 } }
    fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        let end = self.pos.checked_add(N).ok_or_else(|| ColorPipeError::Decode("cursor overflow".into()))?;
        let slice = self.bytes.get(self.pos..end).ok_or_else(|| ColorPipeError::Decode("truncated field".into()))?;
        self.pos = end;
        Ok(slice.try_into().unwrap())
    }
    fn u8(&mut self) -> Result<u8> { Ok(self.take::<1>()?[0]) }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.take()?)) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.take()?)) }
    fn f32(&mut self) -> Result<f32> { Ok(f32::from_le_bytes(self.take()?)) }
    fn f64(&mut self) -> Result<f64> { Ok(f64::from_le_bytes(self.take()?)) }
    fn f32_vec(&mut self, n: usize) -> Result<Vec<f32>> {
        let bytes = n
            .checked_mul(4)
            .ok_or_else(|| ColorPipeError::Decode("curve length overflow".into()))?;
        if self.pos.checked_add(bytes).map_or(true, |end| end > self.bytes.len()) {
            return Err(ColorPipeError::Decode("curve table data truncated".into()));
        }
        let mut values = Vec::with_capacity(n);
        for _ in 0..n {
            values.push(self.f32()?);
        }
        Ok(values)
    }
    fn is_empty(&self) -> bool { self.pos == self.bytes.len() }
}

pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in bytes {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb88320 & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v2_round_trip() {
        let config = RenderConfig { tile_width: 17, halo: 3, workers: 4, precision: Precision::U16, ..Default::default() };
        let encoded = config.encode_v2().unwrap();
        assert_eq!(RenderConfig::decode(&encoded, 4096).unwrap(), config);
    }

    #[test]
    fn v1_gets_legacy_defaults() {
        let config = RenderConfig::default();
        let bytes = encode_v1_legacy(&config).unwrap();
        let decoded = RenderConfig::decode(&bytes, 4096).unwrap();
        assert_eq!(decoded.max_pixels, 64 * 1024 * 1024);
        assert_eq!(decoded.source.white, WhitePoint::d65());
    }

    #[test]
    fn checksum_rejects_corruption() {
        let mut bytes = RenderConfig::default().encode_v2().unwrap();
        bytes[20] ^= 0x40;
        assert!(matches!(RenderConfig::decode(&bytes, 4096), Err(ColorPipeError::Decode(_))));
    }

    #[test]
    fn byte_limit_precedes_parse() {
        let bytes = vec![0; 32];
        assert!(matches!(RenderConfig::decode(&bytes, 8), Err(ColorPipeError::ResourceLimit { .. })));
    }

    fn icc_d50_config() -> RenderConfig {
        use crate::color::icc::{IccProfile, IccTrc};
        use crate::color::{Matrix3, ParametricTrc};
        let matrix = Matrix3::new([
            [0.436_074_7, 0.385_064_9, 0.143_080_4],
            [0.222_504_5, 0.716_878_6, 0.060_616_9],
            [0.013_932_2, 0.097_104_5, 0.714_173_3],
        ])
        .unwrap();
        let trc = IccTrc::Parametric(ParametricTrc {
            function: 3,
            params: vec![2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045],
        });
        let icc = IccProfile {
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
        };
        let source = icc.to_color_profile().unwrap();
        RenderConfig { source, working: ColorProfile::linear_srgb(), output: ColorProfile::srgb(), tile_width: 13, tile_height: 11, halo: 1, workers: 2, ..Default::default() }
    }

    #[test]
    fn v3_classic_round_trip_matches_v2_meaning() {
        let config = RenderConfig { tile_width: 17, halo: 3, workers: 4, precision: Precision::U16, ..Default::default() };
        let v3 = config.encode_v3().unwrap();
        assert_eq!(v3[4], CURRENT_VERSION_V3);
        let decoded = RenderConfig::decode(&v3, 4096).unwrap();
        assert_eq!(decoded, config);
        // A v2 encoding of the same classic config decodes to the same config.
        let v2 = config.encode_v2().unwrap();
        assert_eq!(RenderConfig::decode(&v2, 4096).unwrap(), decoded);
        // Re-encoding the decoded v3 is byte-stable.
        assert_eq!(decoded.encode_v3().unwrap(), v3);
    }

    #[test]
    fn v3_icc_matrix_trc_round_trip_preserves_meaning() {
        let config = icc_d50_config();
        let encoded = config.encode_v3().unwrap();
        assert_eq!(encoded[4], 3);
        let decoded = RenderConfig::decode(&encoded, 1 << 20).unwrap();
        assert_eq!(decoded, config);
        let reencoded = decoded.encode_v3().unwrap();
        assert_eq!(reencoded, encoded);
        // The explicit matrix and parametric curve survived exactly.
        let src = &decoded.source;
        assert!(src.matrix.is_some());
        assert!(matches!(src.transfer, TransferFn::Parametric(_)));
    }

    #[test]
    fn v3_per_channel_curves_round_trip() {
        use crate::color::icc::{IccProfile, IccTrc};
        use crate::color::Matrix3;
        let matrix = Matrix3::new([
            [0.436_074_7, 0.385_064_9, 0.143_080_4],
            [0.222_504_5, 0.716_878_6, 0.060_616_9],
            [0.013_932_2, 0.097_104_5, 0.714_173_3],
        ])
        .unwrap();
        let icc = IccProfile {
            profile_class: *b"mntr",
            data_color_space: *b"RGB ",
            pcs: *b"XYZ ",
            version_major: 4,
            matrix,
            white: WhitePoint::d50(),
            white_xyz: [0.9642, 1.0, 0.8249],
            red_trc: IccTrc::Gamma(2.2),
            green_trc: IccTrc::Table(vec![0.0, 0.25, 0.5, 0.75, 1.0]),
            blue_trc: IccTrc::Identity,
        };
        let source = icc.to_color_profile().unwrap();
        assert!(source.channel_transfer.is_some());
        let config = RenderConfig { source, ..Default::default() };
        let encoded = config.encode_v3().unwrap();
        let decoded = RenderConfig::decode(&encoded, 1 << 20).unwrap();
        assert_eq!(decoded, config);
    }

    #[test]
    fn v2_encoder_refuses_icc_profile() {
        let config = icc_d50_config();
        assert!(matches!(config.encode_v2(), Err(ColorPipeError::Encode(_))));
    }

    #[test]
    fn config_rejects_singular_icc_matrix() {
        use crate::color::Matrix3;
        let singular = Matrix3::new([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]]).unwrap();
        let source = ColorProfile {
            red: Chromaticity::new(0.64, 0.33),
            green: Chromaticity::new(0.30, 0.60),
            blue: Chromaticity::new(0.15, 0.06),
            white: WhitePoint::d50(),
            transfer: TransferFn::Linear,
            matrix: Some(singular),
            channel_transfer: None,
        };
        let config = RenderConfig { source, ..Default::default() };
        assert!(matches!(config.validate(), Err(ColorPipeError::SingularMatrix)));
        assert!(matches!(config.encode_v3(), Err(ColorPipeError::SingularMatrix)));
    }

    #[test]
    fn config_rejects_out_of_range_curves() {
        let source = ColorProfile {
            ..ColorProfile::srgb()
        };
        let mut bad_table = source.clone();
        bad_table.matrix = Some(Matrix3::IDENTITY);
        bad_table.transfer = TransferFn::Table(vec![0.0, 1.5]);
        let config = RenderConfig { source: bad_table, ..Default::default() };
        assert!(config.validate().is_err());
        assert!(config.encode_v3().is_err());

        let mut bad_gamma = ColorProfile::srgb();
        bad_gamma.transfer = TransferFn::Gamma(0.0);
        let config2 = RenderConfig { source: bad_gamma, ..Default::default() };
        assert!(config2.validate().is_err());
    }

    #[test]
    fn v3_checksum_still_rejects_corruption() {
        let mut bytes = icc_d50_config().encode_v3().unwrap();
        bytes[40] ^= 0xff;
        assert!(matches!(RenderConfig::decode(&bytes, 1 << 20), Err(ColorPipeError::Decode(_))));
    }
}
