use crate::error::{ColorPipeError, Result};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TransferFn {
    Linear,
    Srgb,
    Gamma(f32),
    Rec709,
}

impl TransferFn {
    pub fn tag(self) -> u8 { match self { Self::Linear => 0, Self::Srgb => 1, Self::Gamma(_) => 2, Self::Rec709 => 3 } }
    pub fn gamma(self) -> f32 { match self { Self::Gamma(g) => g, _ => 0.0 } }
    pub fn from_tag(tag: u8, gamma: f32) -> Result<Self> {
        match tag {
            0 => Ok(Self::Linear),
            1 => Ok(Self::Srgb),
            2 if gamma.is_finite() && (0.1..=10.0).contains(&gamma) => Ok(Self::Gamma(gamma)),
            2 => Err(ColorPipeError::InvalidProfile("gamma must be finite and in 0.1..=10".into())),
            3 => Ok(Self::Rec709),
            v => Err(ColorPipeError::Decode(format!("invalid transfer tag {v}"))),
        }
    }

    pub fn decode(self, value: f64) -> f64 {
        let sign = value.signum();
        let x = value.abs();
        sign * match self {
            Self::Linear => x,
            Self::Srgb if x <= 0.04045 => x / 12.92,
            Self::Srgb => ((x + 0.055) / 1.055).powf(2.4),
            Self::Gamma(g) => x.powf(g as f64),
            Self::Rec709 if x < 0.081 => x / 4.5,
            Self::Rec709 => ((x + 0.099) / 1.099).powf(1.0 / 0.45),
        }
    }

    pub fn encode(self, value: f64) -> f64 {
        let sign = value.signum();
        let x = value.abs();
        sign * match self {
            Self::Linear => x,
            Self::Srgb if x <= 0.0031308 => 12.92 * x,
            Self::Srgb => 1.055 * x.powf(1.0 / 2.4) - 0.055,
            Self::Gamma(g) => x.powf(1.0 / g as f64),
            Self::Rec709 if x < 0.018 => 4.5 * x,
            Self::Rec709 => 1.099 * x.powf(0.45) - 0.099,
        }
    }
}

/// Minimum number of samples in an explicit transfer table (the two endpoints).
pub const MIN_CURVE_TABLE_ENTRIES: usize = 2;
/// Hard cap on table entries accepted from a config byte stream.
///
/// The count is checked against this limit (and the remaining byte span)
/// before any `Vec` allocation is made, so a hostile count cannot trigger a
/// large allocation.
pub const MAX_CURVE_TABLE_ENTRIES: usize = 4096;

/// One channel's transfer curve as carried by configuration v3.
///
/// The first four variants are wire-compatible with the v1/v2
/// [`TransferFn`] tags and evaluate through the exact same math, so migrating
/// a single-curve profile to three identical [`TransferCurve`]s cannot move
/// any channel result.  [`TransferCurve::Table`] is an explicit, uniformly
/// spaced lookup table: `entries[i]` is the linear-light value produced for
/// encoded input `i / (len - 1)`.
#[derive(Debug, Clone, PartialEq)]
pub enum TransferCurve {
    Linear,
    Srgb,
    Gamma(f32),
    Rec709,
    Table(Vec<f32>),
}

/// Short alias for [`TransferCurve`].
pub type Curve = TransferCurve;

impl TransferCurve {
    /// Wire tag used by the v3 config format.  Tags `0..=3` keep the v1/v2
    /// meanings; `4` is an explicit table.
    pub fn tag(&self) -> u8 {
        match self {
            Self::Linear => 0,
            Self::Srgb => 1,
            Self::Gamma(_) => 2,
            Self::Rec709 => 3,
            Self::Table(_) => 4,
        }
    }

    /// Lossless conversion from the legacy single-curve enum.
    pub fn from_transfer(transfer: TransferFn) -> Self {
        match transfer {
            TransferFn::Linear => Self::Linear,
            TransferFn::Srgb => Self::Srgb,
            TransferFn::Gamma(gamma) => Self::Gamma(gamma),
            TransferFn::Rec709 => Self::Rec709,
        }
    }

    /// The legacy named curve this curve represents, or `None` for a table or
    /// a per-channel curve set that cannot be folded into one [`TransferFn`].
    pub fn to_transfer(&self) -> Option<TransferFn> {
        match self {
            Self::Linear => Some(TransferFn::Linear),
            Self::Srgb => Some(TransferFn::Srgb),
            Self::Gamma(gamma) => Some(TransferFn::Gamma(*gamma)),
            Self::Rec709 => Some(TransferFn::Rec709),
            Self::Table(_) => None,
        }
    }

    /// Build and validate a table curve.
    pub fn table(entries: Vec<f32>) -> Result<Self> {
        let curve = Self::Table(entries);
        curve.validate()?;
        Ok(curve)
    }

    /// Full validation of a curve, including every table entry and the table
    /// length cap.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Gamma(gamma) => TransferFn::from_tag(2, *gamma).map(|_| ()),
            Self::Table(entries) => validate_table(entries),
            _ => Ok(()),
        }
    }

    /// Encoded component -> linear light (the profile decoding transfer).
    pub fn decode(&self, value: f64) -> f64 {
        match self {
            Self::Linear => TransferFn::Linear.decode(value),
            Self::Srgb => TransferFn::Srgb.decode(value),
            Self::Gamma(gamma) => TransferFn::Gamma(*gamma).decode(value),
            Self::Rec709 => TransferFn::Rec709.decode(value),
            Self::Table(entries) => table_decode(entries, value),
        }
    }

    /// Linear light -> encoded component (the inverse transfer).
    pub fn encode(&self, value: f64) -> f64 {
        match self {
            Self::Linear => TransferFn::Linear.encode(value),
            Self::Srgb => TransferFn::Srgb.encode(value),
            Self::Gamma(gamma) => TransferFn::Gamma(*gamma).encode(value),
            Self::Rec709 => TransferFn::Rec709.encode(value),
            Self::Table(entries) => table_encode(entries, value),
        }
    }
}

/// The three independent per-channel curves of one profile (R, G, B).
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelCurves {
    pub r: TransferCurve,
    pub g: TransferCurve,
    pub b: TransferCurve,
}

impl ChannelCurves {
    /// Three identical curves — the migration shape for every v1/v2 profile.
    pub fn uniform(curve: TransferCurve) -> Self {
        Self { r: curve.clone(), g: curve.clone(), b: curve }
    }

    /// Three identical legacy named curves.
    pub fn named(transfer: TransferFn) -> Self {
        Self::uniform(TransferCurve::from_transfer(transfer))
    }

    /// Curve for channel index `0 = R, 1 = G, 2 = B`.
    pub fn get(&self, channel: usize) -> &TransferCurve {
        match channel {
            0 => &self.r,
            1 => &self.g,
            _ => &self.b,
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.r.validate()?;
        self.g.validate()?;
        self.b.validate()?;
        Ok(())
    }

    /// Fold a uniform named curve set back into the legacy single curve.
    /// Returns `None` when the channels differ or any channel is a table.
    pub fn uniform_transfer(&self) -> Option<TransferFn> {
        let r = self.r.to_transfer()?;
        let g = self.g.to_transfer()?;
        let b = self.b.to_transfer()?;
        (r == g && g == b).then_some(r)
    }
}

impl std::ops::Index<usize> for ChannelCurves {
    type Output = TransferCurve;
    fn index(&self, index: usize) -> &Self::Output { self.get(index) }
}

pub fn validate_table(entries: &[f32]) -> Result<()> {
    if entries.len() < MIN_CURVE_TABLE_ENTRIES {
        return Err(ColorPipeError::InvalidProfile(format!(
            "curve table must have at least {MIN_CURVE_TABLE_ENTRIES} entries, got {}",
            entries.len()
        )));
    }
    if entries.len() > MAX_CURVE_TABLE_ENTRIES {
        return Err(ColorPipeError::InvalidProfile(format!(
            "curve table has {} entries; limit is {MAX_CURVE_TABLE_ENTRIES}",
            entries.len()
        )));
    }
    for (index, value) in entries.iter().enumerate() {
        if !value.is_finite() {
            return Err(ColorPipeError::InvalidProfile(format!("curve table entry {index} is not finite")));
        }
        if !(0.0..=1.0).contains(value) {
            return Err(ColorPipeError::InvalidProfile(format!(
                "curve table entry {index}={value} is outside the allowed 0..=1 range"
            )));
        }
    }
    for pair in entries.windows(2) {
        if pair[1] < pair[0] {
            return Err(ColorPipeError::InvalidProfile(
                "curve table entries must be monotonically non-decreasing".into(),
            ));
        }
    }
    Ok(())
}

/// Evaluate a uniform-grid table as encoded-input -> linear-output.
fn table_decode(entries: &[f32], x: f64) -> f64 {
    let n = entries.len();
    let last = (n - 1) as f64;
    if x <= 0.0 {
        let slope = (entries[1] as f64 - entries[0] as f64) * last;
        return entries[0] as f64 + x * slope;
    }
    if x >= 1.0 {
        let slope = (entries[n - 1] as f64 - entries[n - 2] as f64) * last;
        return entries[n - 1] as f64 + (x - 1.0) * slope;
    }
    let position = x * last;
    let segment = (position.floor() as usize).min(n - 2);
    let frac = position - segment as f64;
    let y0 = entries[segment] as f64;
    let y1 = entries[segment + 1] as f64;
    y0 + (y1 - y0) * frac
}

/// Invert [`table_decode`] on the monotone piecewise-linear table.
fn table_encode(entries: &[f32], y: f64) -> f64 {
    let n = entries.len();
    let last = (n - 1) as f64;
    let first = entries[0] as f64;
    let final_value = entries[n - 1] as f64;
    if y <= first {
        let slope = (entries[1] as f64 - first) * last;
        return if slope > 0.0 { (y - first) / slope } else { 0.0 };
    }
    if y >= final_value {
        let slope = (final_value - entries[n - 2] as f64) * last;
        return if slope > 0.0 { 1.0 + (y - final_value) / slope } else { 1.0 };
    }
    // Number of leading entries <= y; the relevant segment is [k-1, k].
    let count_le = entries.partition_point(|&value| (value as f64) <= y);
    let segment = count_le.saturating_sub(1).min(n - 2);
    let y0 = entries[segment] as f64;
    let y1 = entries[segment + 1] as f64;
    if y1 <= y0 {
        return segment as f64 / last;
    }
    let t = (y - y0) / (y1 - y0);
    (segment as f64 + t.clamp(0.0, 1.0)) / last
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transfer_roundtrips_signed_values() {
        for tf in [TransferFn::Srgb, TransferFn::Rec709, TransferFn::Gamma(2.2)] {
            for value in [-0.2, 0.0, 0.003, 0.5, 1.2] {
                assert!((tf.encode(tf.decode(value)) - value).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn named_curve_matches_legacy_transfer_math() {
        for tf in [TransferFn::Linear, TransferFn::Srgb, TransferFn::Rec709, TransferFn::Gamma(2.2), TransferFn::Gamma(0.45)] {
            let curve = TransferCurve::from_transfer(tf);
            assert_eq!(curve.tag(), tf.tag());
            for value in [-1.7, -0.01, 0.0, 0.003, 0.05, 0.42, 0.9, 1.0, 1.3] {
                assert_eq!(curve.decode(value), tf.decode(value));
                assert_eq!(curve.encode(value), tf.encode(value));
            }
            assert_eq!(curve.to_transfer(), Some(tf));
        }
    }

    #[test]
    fn table_curve_interpolates_and_inverts() {
        // sRGB decode sampled at 8 uniform encoded positions.
        let entries: Vec<f32> = (0..=8)
            .map(|i| TransferFn::Srgb.decode(i as f64 / 8.0) as f32)
            .collect();
        let curve = TransferCurve::table(entries.clone()).unwrap();
        assert_eq!(curve.tag(), 4);
        assert!((curve.decode(0.0) as f32 - entries[0]).abs() < 1e-7);
        assert!((curve.decode(1.0) as f32 - entries[8]).abs() < 1e-7);
        for x in [0.0, 0.13, 0.25, 0.37, 0.5, 0.61, 0.75, 0.88, 1.0] {
            let y = curve.decode(x);
            let back = curve.encode(y);
            assert!((back - x).abs() < 1e-6, "table inverse drifted at {x}: {back}");
        }
        // Endpoint extrapolation stays finite and monotone-ish.
        assert!(curve.decode(-0.5).is_finite());
        assert!(curve.decode(1.5).is_finite());
    }

    #[test]
    fn table_validation_rejects_bad_entries() {
        assert!(TransferCurve::table(vec![0.0]).is_err());
        assert!(TransferCurve::table(vec![0.0, 1.0, 2.0]).is_err());
        assert!(TransferCurve::table(vec![0.0, f32::NAN, 1.0]).is_err());
        assert!(TransferCurve::table(vec![0.0, 0.9, 0.8, 1.0]).is_err());
        assert!(TransferCurve::table(vec![0.0; MAX_CURVE_TABLE_ENTRIES + 1]).is_err());
        assert!(TransferCurve::table(vec![0.0, 1.0]).is_ok());
    }

    #[test]
    fn channel_curves_index_and_fold() {
        let set = ChannelCurves { r: TransferCurve::Srgb, g: TransferCurve::Gamma(2.2), b: TransferCurve::Linear };
        assert_eq!(set[0], TransferCurve::Srgb);
        assert_eq!(set.get(2), &TransferCurve::Linear);
        assert!(set.uniform_transfer().is_none());
        let uniform = ChannelCurves::named(TransferFn::Rec709);
        assert_eq!(uniform.uniform_transfer(), Some(TransferFn::Rec709));
        assert!(uniform.validate().is_ok());
    }
}
