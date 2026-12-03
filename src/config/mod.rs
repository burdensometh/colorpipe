use crate::color::{Chromaticity, ColorProfile, GamutMap, TransferFn, WhitePoint};
pub use crate::color::{ChannelCurves, Curve, TransferCurve, MAX_CURVE_TABLE_ENTRIES, MIN_CURVE_TABLE_ENTRIES};
use crate::error::{ColorPipeError, Result};
use crate::pixel::AlphaMode;
use crate::tile::BorderMode;

pub const CONFIG_MAGIC: &[u8; 4] = b"CPCF";
pub const VERSION_V1: u8 = 1;
pub const VERSION_V2: u8 = 2;
pub const VERSION_V3: u8 = 3;
/// The newest on-disk configuration version, which carries per-channel curves.
pub const CURRENT_VERSION: u8 = VERSION_V3;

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

    /// Encode the configuration in the current v3 format (per-channel curves).
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.encode_v3()
    }

    /// Alias for [`RenderConfig::encode`], naming the current format version.
    pub fn encode_current(&self) -> Result<Vec<u8>> {
        self.encode_v3()
    }

    pub fn encode_v2(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(CONFIG_MAGIC);
        out.push(VERSION_V2);
        write_common_header(&mut out, self)?;
        encode_profile(&mut out, &self.source)?;
        encode_profile(&mut out, &self.working)?;
        encode_profile(&mut out, &self.output)?;
        write_checksum(&mut out);
        Ok(out)
    }

    /// Encode configuration v3: every profile carries three independent
    /// transfer curves (R, G, B), each either a legacy named curve or an
    /// explicit validated table.  Output is deterministic: identical configs
    /// always produce identical bytes, and the trailing CRC32 covers all
    /// preceding bytes.
    pub fn encode_v3(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let mut out = Vec::with_capacity(512);
        out.extend_from_slice(CONFIG_MAGIC);
        out.push(VERSION_V3);
        write_common_header(&mut out, self)?;
        encode_profile_v3(&mut out, &self.source)?;
        encode_profile_v3(&mut out, &self.working)?;
        encode_profile_v3(&mut out, &self.output)?;
        write_checksum(&mut out);
        Ok(out)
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
            VERSION_V1 => decode_v1(bytes),
            VERSION_V2 => decode_v2(bytes),
            VERSION_V3 => decode_v3(bytes),
            other => Err(ColorPipeError::Decode(format!("unsupported config version {other}"))),
        }
    }
}

/// Decode any supported configuration (v1/v2/v3) and re-emit it as stable
/// v3 bytes.  This is the explicit migration entry point: v1/v2 single-curve
/// profiles become three identical per-channel curves without changing any
/// channel result.
pub fn migrate_to_v3(bytes: &[u8], max_bytes: usize) -> Result<Vec<u8>> {
    RenderConfig::decode(bytes, max_bytes)?.encode_v3()
}

/// Free-function form of [`RenderConfig::encode_v3`], symmetric with
/// [`encode_v1_legacy`].
pub fn encode_v3(config: &RenderConfig) -> Result<Vec<u8>> {
    config.encode_v3()
}

fn write_common_header(out: &mut Vec<u8>, config: &RenderConfig) -> Result<()> {
    out.push(config.alpha_mode.tag());
    out.push(match config.precision { Precision::U8 => 1, Precision::U16 => 2, Precision::F32 => 3 });
    out.push(config.gamut_map.tag());
    write_u32(out, config.tile_width)?;
    write_u32(out, config.tile_height)?;
    write_u32(out, config.halo)?;
    write_u32(out, config.workers)?;
    write_u64(out, config.max_pixels)?;
    out.push(config.border.tag());
    Ok(())
}

fn write_checksum(out: &mut Vec<u8>) {
    let checksum = crc32(out);
    out.extend_from_slice(&checksum.to_le_bytes());
}

/// Structural minimum length of a v3 blob: magic(4) + version/tags(4) +
/// scalar header(24) + three profiles (32 chromaticity bytes + 3 curve tags
/// each = 35) + CRC(4).  Variable curve payloads only grow from here.
const V3_MIN_LEN: usize = 4 + 4 + 4 * 4 + 8 + 1 + 3 * (32 + 3) + 4;

fn decode_v3(bytes: &[u8]) -> Result<RenderConfig> {
    if bytes.len() < V3_MIN_LEN {
        return Err(ColorPipeError::Decode("truncated v3 config".into()));
    }
    let payload_end = bytes.len() - 4;
    let expected = u32::from_le_bytes(bytes[payload_end..].try_into().unwrap());
    if crc32(&bytes[..payload_end]) != expected {
        return Err(ColorPipeError::Decode("config checksum mismatch".into()));
    }
    let mut c = Cursor::new(&bytes[5..payload_end]);
    let header = read_common_header(&mut c)?;
    let source = decode_profile_v3(&mut c)?;
    let working = decode_profile_v3(&mut c)?;
    let output = decode_profile_v3(&mut c)?;
    if !c.is_empty() {
        return Err(ColorPipeError::Decode("trailing bytes in v3 config".into()));
    }
    let cfg = RenderConfig {
        source,
        working,
        output,
        alpha_mode: header.alpha_mode,
        precision: header.precision,
        gamut_map: header.gamut_map,
        tile_width: header.tile_width as usize,
        tile_height: header.tile_height as usize,
        halo: header.halo as usize,
        workers: header.workers as usize,
        border: header.border,
        max_pixels: header.max_pixels as usize,
    };
    cfg.validate()?;
    Ok(cfg)
}

struct CommonHeader {
    alpha_mode: AlphaMode,
    precision: Precision,
    gamut_map: GamutMap,
    tile_width: u32,
    tile_height: u32,
    halo: u32,
    workers: u32,
    max_pixels: u64,
    border: BorderMode,
}

fn read_common_header(c: &mut Cursor<'_>) -> Result<CommonHeader> {
    let alpha_mode = AlphaMode::from_tag(c.u8()?)?;
    let precision = match c.u8()? {
        1 => Precision::U8,
        2 => Precision::U16,
        3 => Precision::F32,
        v => return Err(ColorPipeError::Decode(format!("invalid precision tag {v}"))),
    };
    let gamut_map = GamutMap::from_tag(c.u8()?)?;
    let tile_width = c.u32()?;
    let tile_height = c.u32()?;
    let halo = c.u32()?;
    let workers = c.u32()?;
    let max_pixels = c.u64()?;
    let border = BorderMode::from_tag(c.u8()?)?;
    Ok(CommonHeader { alpha_mode, precision, gamut_map, tile_width, tile_height, halo, workers, max_pixels, border })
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
    let mut out = Vec::new();
    out.extend_from_slice(CONFIG_MAGIC);
    out.push(VERSION_V1);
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

fn encode_profile(out: &mut Vec<u8>, profile: &ColorProfile) -> Result<()> {
    profile.validate()?;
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
    // v1/v2 carry one curve per profile: migrate it to three identical curves
    // so the v3 execution path evaluates exactly the old semantics.
    let profile = ColorProfile::from_single_transfer(red, green, blue, white, transfer);
    profile.validate()?;
    Ok(profile)
}

/// Encode a v3 profile: the same chromaticity/white block as v2, followed by
/// one curve descriptor per channel in R, G, B order.
fn encode_profile_v3(out: &mut Vec<u8>, profile: &ColorProfile) -> Result<()> {
    profile.validate()?;
    for p in [profile.red, profile.green, profile.blue] {
        out.extend_from_slice(&p.x.to_le_bytes());
        out.extend_from_slice(&p.y.to_le_bytes());
    }
    out.extend_from_slice(&profile.white.x.to_le_bytes());
    out.extend_from_slice(&profile.white.y.to_le_bytes());
    encode_curve(out, &profile.curves.r)?;
    encode_curve(out, &profile.curves.g)?;
    encode_curve(out, &profile.curves.b)?;
    Ok(())
}

fn encode_curve(out: &mut Vec<u8>, curve: &TransferCurve) -> Result<()> {
    curve.validate()?;
    out.push(curve.tag());
    match curve {
        TransferCurve::Linear | TransferCurve::Srgb | TransferCurve::Rec709 => {}
        TransferCurve::Gamma(gamma) => out.extend_from_slice(&gamma.to_le_bytes()),
        TransferCurve::Table(entries) => {
            let count = u32::try_from(entries.len()).map_err(|_| ColorPipeError::Encode("curve table exceeds u32 length".into()))?;
            out.extend_from_slice(&count.to_le_bytes());
            for value in entries {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    Ok(())
}

fn decode_profile_v3(c: &mut Cursor<'_>) -> Result<ColorProfile> {
    let red = Chromaticity::new(c.f32()?, c.f32()?);
    let green = Chromaticity::new(c.f32()?, c.f32()?);
    let blue = Chromaticity::new(c.f32()?, c.f32()?);
    let white = Chromaticity::new(c.f32()?, c.f32()?);
    let curves = ChannelCurves { r: decode_curve(c)?, g: decode_curve(c)?, b: decode_curve(c)? };
    let profile = ColorProfile::with_curves(red, green, blue, white, curves);
    profile.validate()?;
    Ok(profile)
}

/// Decode one curve descriptor.  Every length/count check happens before any
/// table allocation; unknown tags and invalid entries are rejected.
fn decode_curve(c: &mut Cursor<'_>) -> Result<TransferCurve> {
    let tag = c.u8()?;
    match tag {
        0 => Ok(TransferCurve::Linear),
        1 => Ok(TransferCurve::Srgb),
        2 => Ok(TransferCurve::Gamma(TransferFn::from_tag(2, c.f32()?)?.gamma())),
        3 => Ok(TransferCurve::Rec709),
        4 => {
            let count = c.u32()? as usize;
            if count > MAX_CURVE_TABLE_ENTRIES {
                return Err(ColorPipeError::ResourceLimit {
                    resource: "curve table entries",
                    limit: MAX_CURVE_TABLE_ENTRIES,
                    requested: count,
                });
            }
            if count < crate::color::MIN_CURVE_TABLE_ENTRIES {
                return Err(ColorPipeError::Decode(format!("curve table needs at least 2 entries, got {count}")));
            }
            let byte_len = count
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or_else(|| ColorPipeError::Decode("curve table size overflow".into()))?;
            if c.remaining() < byte_len {
                return Err(ColorPipeError::Decode("truncated curve table".into()));
            }
            // Allocation is only reached after the count cap and byte-span
            // checks have passed.
            let mut entries = Vec::with_capacity(count);
            for _ in 0..count {
                entries.push(c.f32()?);
            }
            let curve = TransferCurve::Table(entries);
            curve.validate()?;
            Ok(curve)
        }
        other => Err(ColorPipeError::Decode(format!("unknown curve tag {other}"))),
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
    fn is_empty(&self) -> bool { self.pos == self.bytes.len() }
    fn remaining(&self) -> usize { self.bytes.len() - self.pos }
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
}
