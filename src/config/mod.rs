use crate::color::{Chromaticity, ColorProfile, GamutMap, TransferFn, WhitePoint};
use crate::error::{ColorPipeError, Result};
use crate::orient::Orientation;
use crate::pixel::AlphaMode;
use crate::tile::BorderMode;

pub const CONFIG_MAGIC: &[u8; 4] = b"CPCF";
pub const CURRENT_VERSION: u8 = 3;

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
    /// How the decoded source raster is oriented before rendering. Dimensions in
    /// later tile plans refer to the oriented frame.
    pub orientation: Orientation,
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
            orientation: Orientation::None,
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

    /// Encodes the current (v3) wire format, including stored orientation.
    pub fn encode_v3(&self) -> Result<Vec<u8>> {
        self.encode_v3_with_orientation(self.orientation)
    }

    /// Encodes the v3 format with a caller-chosen orientation, without mutating
    /// the config. Used so a receipt can describe the render that was actually
    /// committed (or nothing at all) without leaking a half-applied orientation.
    pub fn encode_v3_with_orientation(&self, orientation: Orientation) -> Result<Vec<u8>> {
        self.validate()?;
        let mut out = self.encode_header(3)?;
        out.push(orientation.tag());
        self.encode_profiles(&mut out)?;
        finish_crc(&mut out);
        Ok(out)
    }

    /// Writes the historical v2 format, which has no orientation field. Callers
    /// that need the current format use [`Self::encode_v3`].
    pub fn encode_v2(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let mut out = self.encode_header(2)?;
        self.encode_profiles(&mut out)?;
        finish_crc(&mut out);
        Ok(out)
    }

    fn encode_header(&self, version: u8) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(CONFIG_MAGIC);
        out.push(version);
        out.push(self.alpha_mode.tag());
        out.push(match self.precision { Precision::U8 => 1, Precision::U16 => 2, Precision::F32 => 3 });
        out.push(self.gamut_map.tag());
        write_u32(&mut out, self.tile_width)?;
        write_u32(&mut out, self.tile_height)?;
        write_u32(&mut out, self.halo)?;
        write_u32(&mut out, self.workers)?;
        write_u64(&mut out, self.max_pixels)?;
        out.push(self.border.tag());
        Ok(out)
    }

    fn encode_profiles(&self, out: &mut Vec<u8>) -> Result<()> {
        encode_profile(out, &self.source)?;
        encode_profile(out, &self.working)?;
        encode_profile(out, &self.output)?;
        Ok(())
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

fn finish_crc(out: &mut Vec<u8>) {
    let checksum = crc32(out);
    out.extend_from_slice(&checksum.to_le_bytes());
}

fn decode_v3(bytes: &[u8]) -> Result<RenderConfig> {
    // 4 magic + 1 version + 3 tags + 16 counts + 8 max + 1 border + 1 orientation
    // + three v2-sized profiles + 4 checksum.
    if bytes.len() < 5 + 3 + 4 * 4 + 8 + 1 + 1 + 3 * 37 + 4 {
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
    let orientation = Orientation::from_tag(c.u8()?)?;
    let source = decode_profile(&mut c, false)?;
    let working = decode_profile(&mut c, false)?;
    let output = decode_profile(&mut c, false)?;
    if !c.is_empty() {
        return Err(ColorPipeError::Decode("trailing bytes in v3 config".into()));
    }
    let cfg = RenderConfig { source, working, output, alpha_mode, precision, gamut_map, tile_width, tile_height, halo, workers, border, max_pixels, orientation };
    cfg.validate()?;
    Ok(cfg)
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
    let cfg = RenderConfig { source, working, output, alpha_mode, precision, gamut_map, tile_width, tile_height, halo, workers, border, max_pixels, orientation: Orientation::None };
    cfg.validate()?;
    Ok(cfg)
}

/// Version one omitted white points and always interpreted primaries as D65.
pub fn encode_v1_legacy(config: &RenderConfig) -> Result<Vec<u8>> {
    config.validate()?;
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
    let cfg = RenderConfig { source, working, output, alpha_mode, precision, gamut_map, tile_width, tile_height, halo, workers, border, max_pixels: 64 * 1024 * 1024, orientation: Orientation::None };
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
    let profile = ColorProfile { red, green, blue, white, transfer };
    profile.validate()?;
    Ok(profile)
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
    fn v3_round_trip_carries_orientation() {
        let config = RenderConfig { tile_width: 17, halo: 3, workers: 4, precision: Precision::U16, orientation: Orientation::Rotate90, ..Default::default() };
        let encoded = config.encode_v3().unwrap();
        assert_eq!(encoded[4], 3);
        assert_eq!(RenderConfig::decode(&encoded, 4096).unwrap(), config);
    }

    #[test]
    fn v2_writer_omits_orientation_and_reader_defaults_to_none() {
        let config = RenderConfig { tile_width: 5, orientation: Orientation::Rotate90, ..Default::default() };
        let bytes = config.encode_v2().unwrap();
        assert_eq!(bytes[4], 2);
        let decoded = RenderConfig::decode(&bytes, 4096).unwrap();
        assert_eq!(decoded.orientation, Orientation::None);
        assert_eq!(decoded.tile_width, config.tile_width);
    }

    #[test]
    fn orientation_tag_survives_crc_and_rejects_unknown_tag() {
        let mut bytes = RenderConfig { orientation: Orientation::Rotate270, ..Default::default() }.encode_v3().unwrap();
        // Orientation byte sits after magic(4), version(1), tags(3), counts(16),
        // max_pixels(8) and border(1) => index 33.
        let tag_index = 4 + 1 + 3 + 16 + 8 + 1;
        assert_eq!(bytes[tag_index], Orientation::Rotate270.tag());
        bytes[tag_index] = 99;
        // The CRC covers the mutated byte, so decode rejects before parsing a
        // bogus orientation tag.
        assert!(matches!(RenderConfig::decode(&bytes, 4096), Err(ColorPipeError::Decode(_))));
    }

    #[test]
    fn unknown_orientation_tag_is_rejected_with_recomputed_crc() {
        let mut bytes = RenderConfig::default().encode_v3().unwrap();
        let tag_index = 4 + 1 + 3 + 16 + 8 + 1;
        bytes[tag_index] = 99;
        let payload_end = bytes.len() - 4;
        let checksum = crc32(&bytes[..payload_end]).to_le_bytes();
        bytes[payload_end..].copy_from_slice(&checksum);
        assert!(matches!(RenderConfig::decode(&bytes, 4096), Err(ColorPipeError::Decode(_))));
    }

    #[test]
    fn legacy_writer_drops_orientation_metadata() {
        // v2 legacy material never carried orientation; decoding restores None.
        let config = RenderConfig { orientation: Orientation::Rotate90, ..Default::default() };
        let bytes = encode_v1_legacy(&config).unwrap();
        assert_eq!(RenderConfig::decode(&bytes, 4096).unwrap().orientation, Orientation::None);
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
        let mut bytes = RenderConfig::default().encode_v3().unwrap();
        bytes[20] ^= 0x40;
        assert!(matches!(RenderConfig::decode(&bytes, 4096), Err(ColorPipeError::Decode(_))));
    }

    #[test]
    fn byte_limit_precedes_parse() {
        let bytes = vec![0; 32];
        assert!(matches!(RenderConfig::decode(&bytes, 8), Err(ColorPipeError::ResourceLimit { .. })));
    }
}
