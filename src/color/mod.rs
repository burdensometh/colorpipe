mod matrix;
mod transfer;

pub use matrix::Matrix3;
pub use transfer::TransferFn;

use crate::error::{ColorPipeError, Result};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Chromaticity {
    pub x: f32,
    pub y: f32,
}

impl Chromaticity {
    pub const fn new(x: f32, y: f32) -> Self { Self { x, y } }
    pub fn validate(self, label: &str) -> Result<()> {
        if !self.x.is_finite() || !self.y.is_finite() || self.x < 0.0 || self.y <= 0.0 || self.x + self.y > 1.0 {
            return Err(ColorPipeError::InvalidProfile(format!("{label} chromaticity is outside the xy triangle")));
        }
        Ok(())
    }
    pub fn xyz_y1(self) -> [f64; 3] {
        let x = self.x as f64;
        let y = self.y as f64;
        [x / y, 1.0, (1.0 - x - y) / y]
    }
}

pub type WhitePoint = Chromaticity;
impl WhitePoint {
    pub const fn d65() -> Self { Self::new(0.3127, 0.3290) }
    pub const fn d50() -> Self { Self::new(0.34567, 0.35850) }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorProfile {
    pub red: Chromaticity,
    pub green: Chromaticity,
    pub blue: Chromaticity,
    pub white: WhitePoint,
    pub transfer: TransferFn,
}

impl ColorProfile {
    pub const fn srgb() -> Self {
        Self { red: Chromaticity::new(0.64, 0.33), green: Chromaticity::new(0.30, 0.60), blue: Chromaticity::new(0.15, 0.06), white: WhitePoint::d65(), transfer: TransferFn::Srgb }
    }
    pub const fn linear_srgb() -> Self { Self { transfer: TransferFn::Linear, ..Self::srgb() } }
    pub const fn display_p3() -> Self {
        Self { red: Chromaticity::new(0.68, 0.32), green: Chromaticity::new(0.265, 0.690), blue: Chromaticity::new(0.150, 0.060), white: WhitePoint::d65(), transfer: TransferFn::Srgb }
    }
    pub const fn rec2020() -> Self {
        Self { red: Chromaticity::new(0.708, 0.292), green: Chromaticity::new(0.170, 0.797), blue: Chromaticity::new(0.131, 0.046), white: WhitePoint::d65(), transfer: TransferFn::Rec709 }
    }
    pub fn validate(self) -> Result<()> {
        self.red.validate("red")?;
        self.green.validate("green")?;
        self.blue.validate("blue")?;
        self.white.validate("white")?;
        let area = signed_area(self.red, self.green, self.blue);
        if area <= 1.0e-4 {
            return Err(ColorPipeError::InvalidProfile("primaries must be non-collinear and counter-clockwise".into()));
        }
        if let TransferFn::Gamma(g) = self.transfer { TransferFn::from_tag(2, g)?; }
        self.rgb_to_xyz()?;
        Ok(())
    }
    pub fn rgb_to_xyz(self) -> Result<Matrix3> {
        let r = self.red.xyz_y1();
        let g = self.green.xyz_y1();
        let b = self.blue.xyz_y1();
        let primaries = Matrix3::new([[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]])?;
        let scale = primaries.inverse()?.mul_vec(self.white.xyz_y1());
        if scale.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(ColorPipeError::InvalidProfile("white point is not inside the primary gamut".into()));
        }
        Ok(primaries.mul(Matrix3::diagonal(scale)))
    }
    pub fn xyz_to_rgb(self) -> Result<Matrix3> { self.rgb_to_xyz()?.inverse() }
}

fn signed_area(a: Chromaticity, b: Chromaticity, c: Chromaticity) -> f32 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GamutMap { Clip, PreserveLuma, Compress, PerceptualCompress }
impl GamutMap {
    pub fn tag(self) -> u8 { match self { Self::Clip => 0, Self::PreserveLuma => 1, Self::Compress => 2, Self::PerceptualCompress => 3 } }
    pub fn from_tag(tag: u8) -> Result<Self> { match tag { 0 => Ok(Self::Clip), 1 => Ok(Self::PreserveLuma), 2 => Ok(Self::Compress), 3 => Ok(Self::PerceptualCompress), v => Err(ColorPipeError::Decode(format!("invalid gamut map tag {v}"))) } }
    pub fn map(self, rgb: [f64; 3]) -> [f64; 3] {
        match self {
            Self::Clip => rgb.map(|v| v.clamp(0.0, 1.0)),
            Self::PreserveLuma => preserve_luma(rgb),
            Self::Compress => compress(rgb),
            Self::PerceptualCompress => perceptual_compress(rgb),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ColorTransform {
    pub source: ColorProfile,
    pub destination: ColorProfile,
    linear_matrix: Matrix3,
}

impl ColorTransform {
    pub fn new(source: ColorProfile, destination: ColorProfile) -> Result<Self> {
        source.validate()?;
        destination.validate()?;
        let source_to_xyz = source.rgb_to_xyz()?;
        let adaptation = bradford_adaptation(source.white, destination.white)?;
        let xyz_to_destination = destination.xyz_to_rgb()?;
        Ok(Self { source, destination, linear_matrix: xyz_to_destination.mul(adaptation).mul(source_to_xyz) })
    }
    pub fn convert_encoded(self, rgb: [f64; 3], gamut: GamutMap) -> [f64; 3] {
        let linear = rgb.map(|v| self.source.transfer.decode(v));
        let target_linear = gamut.map(self.linear_matrix.mul_vec(linear));
        target_linear.map(|v| self.destination.transfer.encode(v))
    }
    pub fn convert_linear(self, rgb: [f64; 3], gamut: GamutMap) -> [f64; 3] { gamut.map(self.linear_matrix.mul_vec(rgb)) }
    pub fn matrix(self) -> Matrix3 { self.linear_matrix }
}

pub fn bradford_adaptation(source: WhitePoint, destination: WhitePoint) -> Result<Matrix3> {
    if source == destination { return Ok(Matrix3::IDENTITY); }
    source.validate("source white")?;
    destination.validate("destination white")?;
    let bradford = Matrix3::new([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])?;
    let inverse = bradford.inverse()?;
    let src = bradford.mul_vec(source.xyz_y1());
    let dst = bradford.mul_vec(destination.xyz_y1());
    if src.iter().any(|v| v.abs() < 1e-12) { return Err(ColorPipeError::InvalidProfile("source white cannot be adapted".into())); }
    Ok(inverse.mul(Matrix3::diagonal([dst[0]/src[0], dst[1]/src[1], dst[2]/src[2]])).mul(bradford))
}

fn preserve_luma(rgb: [f64; 3]) -> [f64; 3] {
    if rgb.iter().all(|v| (0.0..=1.0).contains(v)) { return rgb; }
    let y = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    let neutral = [y, y, y];
    let mut t: f64 = 1.0;
    for i in 0..3 {
        let d = rgb[i] - neutral[i];
        if d > 0.0 { t = t.min((1.0 - neutral[i]) / d); }
        else if d < 0.0 { t = t.min((0.0 - neutral[i]) / d); }
    }
    [0,1,2].map(|i| (neutral[i] + t.clamp(0.0, 1.0) * (rgb[i] - neutral[i])).clamp(0.0, 1.0))
}

fn compress(rgb: [f64; 3]) -> [f64; 3] {
    let min = rgb.iter().copied().fold(f64::INFINITY, f64::min);
    let max = rgb.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if min >= 0.0 && max <= 1.0 { return rgb; }
    let center = 0.5;
    let scale = (max - center).abs().max((min - center).abs()).max(0.5);
    rgb.map(|v| (center + (v - center) * 0.5 / scale).clamp(0.0, 1.0))
}

/// Rec.709 luma weights of the sRGB primaries, shared by the
/// lightness-preserving gamut maps.
const LUMA_WEIGHTS: [f64; 3] = [0.2126, 0.7152, 0.0722];

fn luma(rgb: [f64; 3]) -> f64 { LUMA_WEIGHTS[0] * rgb[0] + LUMA_WEIGHTS[1] * rgb[1] + LUMA_WEIGHTS[2] * rgb[2] }

/// CIE L* perceptual lightness of a linear luminance: 0..=1 maps to 0..=100.
fn perceptual_lightness(y: f64) -> f64 {
    const EPSILON: f64 = 216.0 / 24389.0;
    const KAPPA: f64 = 24389.0 / 27.0;
    if y > EPSILON { 116.0 * y.cbrt() - 16.0 } else { KAPPA * y }
}

/// Inverse of [`perceptual_lightness`] for lightness in 0..=100.
fn lightness_to_luma(lightness: f64) -> f64 {
    const KAPPA: f64 = 24389.0 / 27.0;
    if lightness > 8.0 { ((lightness + 16.0) / 116.0).powi(3) } else { lightness / KAPPA }
}

/// Perceptual-lightness-preserving wide-gamut compression.
///
/// Colors already inside the gamut cube are returned component-wise
/// unchanged.  Otherwise the CIE L* lightness is preserved whenever the
/// luminance itself is representable; out-of-range lightness (highlights
/// above 1, sub-blacks below 0) is compressed monotonically onto the
/// nearest gamut boundary.  Chroma is then scaled toward the neutral axis
/// of that lightness until every component fits.  Finite input always
/// produces a finite result inside `0..=1`.
fn perceptual_compress(rgb: [f64; 3]) -> [f64; 3] {
    if rgb.iter().all(|v| (0.0..=1.0).contains(v)) { return rgb; }
    let y = luma(rgb);
    let neutral = lightness_to_luma(perceptual_lightness(y).clamp(0.0, 100.0));
    let mut t: f64 = 1.0;
    for i in 0..3 {
        let d = rgb[i] - y;
        if d > 0.0 { t = t.min((1.0 - neutral) / d); }
        else if d < 0.0 { t = t.min((0.0 - neutral) / d); }
    }
    let t = t.clamp(0.0, 1.0);
    [0, 1, 2].map(|i| (neutral + t * (rgb[i] - y)).clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn srgb_matrix_matches_reference() { let m=ColorProfile::srgb().rgb_to_xyz().unwrap(); assert!((m.m[0][0]-0.41239).abs()<1e-4); assert!((m.m[1][1]-0.71517).abs()<1e-4); }
    #[test] fn profile_round_trip() { let a=ColorTransform::new(ColorProfile::srgb(),ColorProfile::display_p3()).unwrap(); let b=ColorTransform::new(ColorProfile::display_p3(),ColorProfile::srgb()).unwrap(); let v=[0.2,0.4,0.7]; let w=b.convert_encoded(a.convert_encoded(v,GamutMap::Clip),GamutMap::Clip); for i in 0..3 {assert!((v[i]-w[i]).abs()<1e-6);} }
    #[test] fn d65_d50_is_invertible() { let a=bradford_adaptation(WhitePoint::d65(),WhitePoint::d50()).unwrap(); let b=bradford_adaptation(WhitePoint::d50(),WhitePoint::d65()).unwrap(); let p=[0.3,0.4,0.2]; let q=b.mul_vec(a.mul_vec(p)); for i in 0..3 {assert!((p[i]-q[i]).abs()<1e-10);} }
    #[test] fn invalid_primaries_fail() { let p=ColorProfile {green:Chromaticity::new(0.5,0.25),..ColorProfile::srgb()}; assert!(p.validate().is_err()); }

    #[test]
    fn perceptual_compress_keeps_in_gamut_componentwise() {
        for rgb in [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 0.5], [0.25, 0.5, 0.75], [0.0, 1.0, 0.0], [0.003, 0.5, 1.0]] {
            assert_eq!(GamutMap::PerceptualCompress.map(rgb), rgb);
        }
    }

    #[test]
    fn perceptual_compress_preserves_lightness() {
        for rgb in [[1.4, 0.35, -0.1], [1.2, 0.1, 0.05], [0.9, -0.2, 0.3], [-0.05, 0.4, 1.1]] {
            let out = GamutMap::PerceptualCompress.map(rgb);
            let y_in = luma(rgb);
            let y_out = luma(out);
            assert!(out.iter().all(|v| (0.0..=1.0).contains(v)), "{rgb:?} -> {out:?}");
            assert!((y_in - y_out).abs() < 1e-9, "{rgb:?}: luma {y_in} -> {y_out}");
        }
    }

    #[test]
    fn perceptual_compress_highlights_stay_finite_and_monotonic() {
        // Chromatic highlight ramp crossing the gamut boundary at v = 1.
        let mut previous = [0.0f64; 3];
        for i in 0..=60 {
            let v = 0.5 * 10f64.powf(i as f64 / 10.0);
            let out = GamutMap::PerceptualCompress.map([v, 0.6 * v, 0.3 * v]);
            assert!(out.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)), "{v} -> {out:?}");
            assert!(out.iter().zip(previous).all(|(a, b)| *a >= b), "not monotonic at {v}: {previous:?} -> {out:?}");
            previous = out;
        }
        // Achromatic highlight ramp.
        let mut last = 0.0;
        for i in 0..=40 {
            let v = 10f64.powf(i as f64 / 10.0);
            let out = GamutMap::PerceptualCompress.map([v, v, v]);
            assert!(out.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
            assert!(out[0] >= last, "not monotonic at {v}");
            last = out[0];
        }
    }

    #[test]
    fn perceptual_compress_handles_extremes() {
        for rgb in [[1e300, 0.0, 0.0], [-1e300, 0.2, 0.3], [2.0, -1.0, 0.5], [0.0, 0.0, 1.0000001], [-0.0000001, 0.5, 0.5]] {
            let out = GamutMap::PerceptualCompress.map(rgb);
            assert!(out.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)), "{rgb:?} -> {out:?}");
        }
    }

    #[test]
    fn gamut_map_tag_round_trip() {
        for g in [GamutMap::Clip, GamutMap::PreserveLuma, GamutMap::Compress, GamutMap::PerceptualCompress] {
            assert_eq!(GamutMap::from_tag(g.tag()).unwrap(), g);
        }
        assert!(GamutMap::from_tag(4).is_err());
    }
}
