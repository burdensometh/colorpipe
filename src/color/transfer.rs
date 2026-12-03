use crate::error::{ColorPipeError, Result};

/// A parametric ICC tone reproduction curve (`paraType`, ICC.1 Table 65,
/// function types 0..=4).
///
/// The curve direction is encoded-component -> linear light, matching
/// [`TransferFn::decode`].  Parameters are stored as f32 (the config wire
/// format); the ICC reader decodes the on-disk s15Fixed16 values into them.
#[derive(Debug, Clone, PartialEq)]
pub struct ParametricTrc {
    /// ICC parametric function type (`0..=4`).
    pub function: u8,
    /// Parameters in the tag's left-to-right order.
    pub params: Vec<f32>,
}

impl ParametricTrc {
    /// Number of s15Fixed16 parameters required by each ICC function type.
    pub fn param_count(function: u8) -> Option<usize> {
        match function {
            0 => Some(1),
            1 => Some(3),
            2 => Some(4),
            3 => Some(5),
            4 => Some(7),
            _ => None,
        }
    }

    pub fn validate(&self) -> Result<()> {
        let expected = Self::param_count(self.function).ok_or_else(|| {
            ColorPipeError::InvalidProfile(format!(
                "unsupported parametric TRC function type {}",
                self.function
            ))
        })?;
        if self.params.len() != expected {
            return Err(ColorPipeError::InvalidProfile(format!(
                "parametric TRC type {} requires {expected} parameters, got {}",
                self.function,
                self.params.len()
            )));
        }
        if self.params.iter().any(|p| !p.is_finite()) {
            return Err(ColorPipeError::InvalidProfile(
                "parametric TRC contains a non-finite parameter".into(),
            ));
        }
        let gamma = self.params[0] as f64;
        if !(0.1..=10.0).contains(&gamma) {
            return Err(ColorPipeError::InvalidProfile(format!(
                "TRC gamma exponent {gamma} is outside the allowed 0.1..=10 range"
            )));
        }
        Ok(())
    }

    /// Evaluate the curve in the encoded -> linear direction.
    pub fn decode(&self, x: f64) -> f64 {
        let p = |i: usize| self.params[i] as f64;
        let gamma = p(0);
        let pow = |base: f64| {
            if base > 0.0 {
                base.powf(gamma)
            } else {
                0.0
            }
        };
        match self.function {
            // Y = X^gamma
            0 => {
                if x < 0.0 {
                    if (gamma - 1.0).abs() < 1e-12 {
                        x
                    } else {
                        0.0
                    }
                } else {
                    x.powf(gamma)
                }
            }
            // CIE 122-1996: Y = (aX+b)^gamma for X >= -b/a, else 0.
            1 => {
                let (a, b) = (p(1), p(2));
                if a.abs() < 1e-12 {
                    0.0
                } else {
                    let cutoff = -b / a;
                    if x >= cutoff {
                        pow(a * x + b)
                    } else {
                        0.0
                    }
                }
            }
            // IEC 61966-3: Y = (aX+b)^gamma + c for X >= -b/a, else c.
            2 => {
                let (a, b, c) = (p(1), p(2), p(3));
                if a.abs() < 1e-12 {
                    c
                } else {
                    let cutoff = (-b / a).max(0.0);
                    if x >= cutoff {
                        pow(a * x + b) + c
                    } else {
                        c
                    }
                }
            }
            // IEC 61966-2-1 (sRGB): piecewise linear / power.
            3 => {
                let (a, b, c, d) = (p(1), p(2), p(3), p(4));
                if x >= d {
                    pow(a * x + b)
                } else {
                    c * x
                }
            }
            // General segmented curve: power+e above d, linear cX+f below.
            4 => {
                let (a, b, c, d, e, f) = (p(1), p(2), p(3), p(4), p(5), p(6));
                if x >= d {
                    pow(a * x + b) + e
                } else {
                    c * x + f
                }
            }
            _ => 0.0,
        }
    }

    /// Inverse (linear -> encoded) by monotone bisection.  TRC functions are
    /// non-decreasing on their domain; the engine only ever passes values in
    /// `0..=1` after gamut mapping.
    pub fn encode(&self, y: f64) -> f64 {
        inverse_monotone(|x| self.decode(x), y)
    }
}

/// Bisect the inverse of a non-decreasing function.  The bracket is expanded
/// when `y` lies outside `f(0)..f(1)`.
pub(crate) fn inverse_monotone(f: impl Fn(f64) -> f64, y: f64) -> f64 {
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    if y < f(lo) {
        let mut step = 1.0_f64;
        while f(lo) > y && step < 1.0e9 {
            lo -= step;
            step *= 2.0;
        }
    } else if y > f(hi) {
        let mut step = 1.0_f64;
        while f(hi) < y && step < 1.0e9 {
            hi += step;
            step *= 2.0;
        }
    }
    for _ in 0..72 {
        let mid = (lo + hi) * 0.5;
        if f(mid) <= y {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) * 0.5
}

/// Evaluate a sampled ICC `curvType` table.  Entry `i` sits at input
/// `i / (n - 1)`; segments are linearly interpolated and the end segments are
/// extrapolated so out-of-domain values stay well-defined.
pub fn table_decode(table: &[f32], x: f64) -> f64 {
    let n = table.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return table[0] as f64;
    }
    let t = |i: usize| table[i] as f64;
    let last = n - 1;
    let scale = (n - 1) as f64;
    let pos = x * scale;
    if pos <= 0.0 {
        // Extrapolate the first segment.
        let slope = (t(1) - t(0)) * scale;
        return t(0) + pos * slope / scale; // == t(0) + x * (t(1)-t(0))*scale
    }
    if pos >= last as f64 {
        let slope = (t(last) - t(last - 1)) * scale;
        return t(last) + (x - 1.0) * slope;
    }
    let i = pos.floor() as usize;
    let frac = pos - i as f64;
    t(i) * (1.0 - frac) + t(i + 1) * frac
}

/// Inverse of [`table_decode`] via monotone bisection (tables are required to
/// be finite values in `0..=1`; valid ICC tables are non-decreasing).
pub fn table_encode(table: &[f32], y: f64) -> f64 {
    inverse_monotone(|x| table_decode(table, x), y)
}

#[derive(Debug, Clone, PartialEq)]
pub enum TransferFn {
    Linear,
    Srgb,
    Gamma(f32),
    Rec709,
    /// Sampled ICC TRC (`curvType` with two or more `u16` entries), normalized
    /// to `0..=1` and stored in encoded -> linear direction.
    Table(Vec<f32>),
    /// Parametric ICC TRC (`paraType`).
    Parametric(ParametricTrc),
}

impl TransferFn {
    pub fn tag(&self) -> u8 {
        match self {
            Self::Linear => 0,
            Self::Srgb => 1,
            Self::Gamma(_) => 2,
            Self::Rec709 => 3,
            Self::Table(_) => 4,
            Self::Parametric(_) => 5,
        }
    }
    pub fn gamma(&self) -> f32 {
        match self {
            Self::Gamma(g) => *g,
            _ => 0.0,
        }
    }
    pub fn from_tag(tag: u8, gamma: f32) -> Result<Self> {
        match tag {
            0 => Ok(Self::Linear),
            1 => Ok(Self::Srgb),
            2 if gamma.is_finite() && (0.1..=10.0).contains(&gamma) => Ok(Self::Gamma(gamma)),
            2 => Err(ColorPipeError::InvalidProfile(
                "gamma must be finite and in 0.1..=10".into(),
            )),
            3 => Ok(Self::Rec709),
            v => Err(ColorPipeError::Decode(format!("invalid transfer tag {v}"))),
        }
    }

    /// Validate the curve's domain/range constraints.
    pub fn validate_curve(&self) -> Result<()> {
        match self {
            Self::Gamma(g) => Self::from_tag(2, *g).map(|_| ()),
            Self::Table(t) => {
                if t.len() < 2 {
                    return Err(ColorPipeError::InvalidProfile(
                        "curve table must contain at least two entries".into(),
                    ));
                }
                if t.iter().any(|v| !v.is_finite() || !(0.0..=1.0).contains(v)) {
                    return Err(ColorPipeError::InvalidProfile(
                        "curve table entries must be finite and within 0..=1".into(),
                    ));
                }
                Ok(())
            }
            Self::Parametric(p) => p.validate(),
            _ => Ok(()),
        }
    }

    pub fn decode(&self, value: f64) -> f64 {
        let sign = value.signum();
        let x = value.abs();
        sign * match self {
            Self::Linear => x,
            Self::Srgb if x <= 0.04045 => x / 12.92,
            Self::Srgb => ((x + 0.055) / 1.055).powf(2.4),
            Self::Gamma(g) => x.powf(*g as f64),
            Self::Rec709 if x < 0.081 => x / 4.5,
            Self::Rec709 => ((x + 0.099) / 1.099).powf(1.0 / 0.45),
            Self::Table(t) => table_decode(t, x),
            Self::Parametric(p) => p.decode(x),
        }
    }

    pub fn encode(&self, value: f64) -> f64 {
        let sign = value.signum();
        let x = value.abs();
        sign * match self {
            Self::Linear => x,
            Self::Srgb if x <= 0.0031308 => 12.92 * x,
            Self::Srgb => 1.055 * x.powf(1.0 / 2.4) - 0.055,
            Self::Gamma(g) => x.powf(1.0 / *g as f64),
            Self::Rec709 if x < 0.018 => 4.5 * x,
            Self::Rec709 => 1.099 * x.powf(0.45) - 0.099,
            Self::Table(t) => table_encode(t, x),
            Self::Parametric(p) => p.encode(x),
        }
    }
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
    fn table_curve_roundtrips() {
        // A gamma-2.2-ish table sampled at 17 grid points.
        let table: Vec<f32> = (0..=16).map(|i| ((i as f64 / 16.0).powf(2.2) * 65535.0).round() as f32 / 65535.0).collect();
        let tf = TransferFn::Table(table);
        for x in [0.0, 0.01, 0.07, 0.25, 0.5, 0.9, 1.0] {
            let y = tf.decode(x);
            let back = tf.encode(y);
            assert!((back - x).abs() < 1e-6, "x={x} back={back}");
        }
        assert!(tf.validate_curve().is_ok());
    }

    #[test]
    fn parametric_srgb_matches_builtin() {
        let p = ParametricTrc {
            function: 3,
            params: vec![2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045],
        };
        p.validate().unwrap();
        let tf = TransferFn::Parametric(p);
        for x in [0.0, 0.001, 0.03, 0.04045, 0.2, 0.5, 1.0] {
            assert!((tf.decode(x) - TransferFn::Srgb.decode(x)).abs() < 2e-3, "x={x}");
            assert!((tf.encode(tf.decode(x)) - x).abs() < 1e-8);
        }
    }

    #[test]
    fn rejects_out_of_range_gamma_and_table() {
        assert!(TransferFn::Gamma(0.0).validate_curve().is_err());
        assert!(TransferFn::Gamma(100.0).validate_curve().is_err());
        assert!(TransferFn::Table(vec![0.0, 1.5]).validate_curve().is_err());
        assert!(TransferFn::Table(vec![0.0]).validate_curve().is_err());
        let bad = ParametricTrc { function: 0, params: vec![1000.0] };
        assert!(bad.validate().is_err());
        let wrong_count = ParametricTrc { function: 3, params: vec![2.4, 1.0] };
        assert!(wrong_count.validate().is_err());
    }
}
