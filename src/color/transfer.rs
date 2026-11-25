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
}
