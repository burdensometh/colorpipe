//! Deterministic error-diffusion dithering for integer output.
//!
//! Dithering is an *encoding* step.  It runs only on the already encoded (output
//! gamut) RGB components, immediately before those components are quantized to
//! integers.  Alpha is never touched: it is quantized with the same rounding
//! rule as the undithered path, so enabling dithering cannot change an alpha
//! sample byte.
//!
//! The diffusion schedule is a whole-image raster scan, left to right and top
//! to bottom, using the Floyd–Steinberg kernel:
//!
//! ```text
//!          current          7/16 (right)
//!   3/16 (down-left)  5/16 (down)  1/16 (down-right)
//! ```
//!
//! The scan is the *definition*: tiles describe how the resulting samples are
//! partitioned for publication, never a different error schedule.  The
//! per-pixel state is carried in `f64`; every tile's incoming edge state is
//! therefore exactly the whole-image raster-scan state at that boundary, so a
//! tile-partitioned run and a direct run produce bit-identical integers.  Worker
//! count and failure injection cannot change the bytes because every attempt
//! starts from zero error state and no state is shared between attempts.

use crate::config::Precision;
use crate::error::{ColorPipeError, Result};
use crate::pixel::{quantize_u16, quantize_u8, Image};
use crate::tile::{FailureSchedule, TilePlan};

/// Selects the integer-output dithering strategy.
///
/// `Off` is the historical encoding behaviour and is byte-for-byte identical
/// to the pre-dither encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DitherMode {
    /// No dithering; plain rounding.
    #[default]
    Off,
    /// Deterministic Floyd–Steinberg error diffusion on encoded RGB.
    FloydSteinberg,
}

impl DitherMode {
    /// Historical / no-dither spelling.
    pub const NONE: Self = Self::Off;
    /// Camel-case alias for callers that spell it `DitherMode::None`.
    #[allow(non_upper_case_globals)]
    pub const None: Self = Self::Off;
    /// Short spelling for Floyd–Steinberg.
    pub const FS: Self = Self::FloydSteinberg;

    pub fn tag(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::FloydSteinberg => 1,
        }
    }

    pub fn from_tag(tag: u8) -> Result<Self> {
        match tag {
            0 => Ok(Self::Off),
            1 => Ok(Self::FloydSteinberg),
            other => Err(ColorPipeError::Decode(format!("invalid dither mode tag {other}"))),
        }
    }

    /// True when no diffusion should be performed.
    pub fn is_off(self) -> bool {
        self == Self::Off
    }
}

/// Alias kept for callers that spell the configuration type `Dither`.
pub type Dither = DitherMode;

#[derive(Debug, Clone, Copy)]
struct Quantizer {
    max: f64,
    u16_samples: bool,
}

impl Quantizer {
    fn for_precision(precision: Precision) -> Result<Self> {
        match precision {
            Precision::U8 => Ok(Self { max: 255.0, u16_samples: false }),
            Precision::U16 => Ok(Self { max: 65535.0, u16_samples: true }),
            Precision::F32 => Err(ColorPipeError::Encode(
                "integer dithering requires U8 or U16 output precision".into(),
            )),
        }
    }

    /// Round a clamped normalized value to an integer level in `0..=max`.
    fn rounded(self, value: f64) -> f64 {
        // `value` is already clamped, so the product is in `0..=max`.
        (value * self.max).round_ties_even()
    }

    fn plain(self, value: f64) -> u16 {
        if self.u16_samples {
            quantize_u16(value as f32) as u16
        } else {
            quantize_u8(value as f32) as u16
        }
    }
}

/// Quantize RGB samples for integer output, optionally applying deterministic
/// error diffusion.  Alpha is intentionally absent from this result.
///
/// `Off` reproduces the historical rounding (`quantize_u8` / `quantize_u16`).
pub fn quantize_rgb(image: &Image, precision: Precision, mode: DitherMode) -> Result<Vec<[u16; 3]>> {
    let q = Quantizer::for_precision(precision)?;
    match mode {
        DitherMode::Off => Ok(quantize_rgb_plain(image, q)),
        DitherMode::FloydSteinberg => quantize_rgb_floyd_steinberg(image, q),
    }
}

/// Tile-partitioned variant of [`quantize_rgb`].
///
/// The diffusion itself is a whole-image raster scan (that is the definition);
/// tiles control publication/ownership and are validated here.  The function is
/// nevertheless worker-count invariant and produces exactly the same integers
/// as [`quantize_rgb`].
pub fn quantize_rgb_tiled(
    image: &Image,
    precision: Precision,
    mode: DitherMode,
    tile_width: usize,
    tile_height: usize,
    workers: usize,
    failures: FailureSchedule,
) -> Result<Vec<[u16; 3]>> {
    let q = Quantizer::for_precision(precision)?;
    if workers == 0 {
        return Err(ColorPipeError::InvalidConfig("worker count must be non-zero".into()));
    }
    let plan = TilePlan::new(image.width(), image.height(), tile_width, tile_height, 0)?;
    plan.validate_cover()?;
    let failures = failures.normalized();
    // Failure injection is honored regardless of mode (mirroring
    // `render_tiled`), but the successful bytes are unchanged.
    if mode.is_off() {
        if let Some(tile) = plan.tiles.iter().find(|t| failures.should_fail(t.id)) {
            return Err(ColorPipeError::InjectedFailure { tile_id: tile.id });
        }
        return Ok(quantize_rgb_plain(image, q));
    }
    // Floyd–Steinberg has a strict raster dependency; tiles select ownership and
    // failure granularity only.  The function returns the exact whole-image scan
    // integers for every worker count.
    quantize_rgb_floyd_steinberg_tiled(image, q, &plan, workers, &failures)
}

/// Convenience alias with an explicit "tiled" name.
pub fn quantize_rgb_dithered(image: &Image, precision: Precision, mode: DitherMode) -> Result<Vec<[u16; 3]>> {
    quantize_rgb(image, precision, mode)
}

fn quantize_rgb_plain(image: &Image, q: Quantizer) -> Vec<[u16; 3]> {
    let mut out = Vec::with_capacity(image.len());
    for p in image.pixels() {
        out.push([q.plain(p.r as f64), q.plain(p.g as f64), q.plain(p.b as f64)]);
    }
    out
}

fn quantize_rgb_floyd_steinberg(image: &Image, q: Quantizer) -> Result<Vec<[u16; 3]>> {
    floyd_steinberg_scan(image, q, None, None)
}

/// The one true Floyd–Steinberg raster scan.  `owner`/`failures` are the optional
/// tile-publication overlay; they never change the sample values, only whether
/// the attempt aborts.  Keeping a single implementation guarantees that the
/// tiled and whole-image paths cannot drift apart.
fn floyd_steinberg_scan(
    image: &Image,
    q: Quantizer,
    owner: Option<&[usize]>,
    failures: Option<&FailureSchedule>,
) -> Result<Vec<[u16; 3]>> {
    let width = image.width();
    let max = q.max;
    let mut current: Vec<[f64; 3]> = vec![[0.0; 3]; width];
    let mut next: Vec<[f64; 3]> = vec![[0.0; 3]; width];
    let mut out = Vec::with_capacity(image.len());

    for y in 0..image.height() {
        let row = &image.pixels()[y * width..(y + 1) * width];
        for x in 0..width {
            if let (Some(owner), Some(failures)) = (owner, failures) {
                if failures.should_fail(owner[y * width + x]) {
                    // Abort before contributing error onward.
                    return Err(ColorPipeError::InjectedFailure { tile_id: owner[y * width + x] });
                }
            }
            let p = row[x];
            let base = [p.r as f64, p.g as f64, p.b as f64];
            let mut levels = [0u16; 3];
            let mut errors = [0.0f64; 3];
            for c in 0..3 {
                let value = (base[c] + current[x][c]).clamp(0.0, 1.0);
                let level = q.rounded(value);
                levels[c] = if q.u16_samples { level as u16 } else { level as u8 as u16 };
                errors[c] = value - level / max;
            }
            out.push(levels);

            // Right: 7/16, within the current row.
            if x + 1 < width {
                for c in 0..3 {
                    current[x + 1][c] += errors[c] * (7.0 / 16.0);
                }
            }
            if y + 1 < image.height() {
                // Down-left: 3/16.
                if x > 0 {
                    for c in 0..3 {
                        next[x - 1][c] += errors[c] * (3.0 / 16.0);
                    }
                }
                // Down: 5/16.
                for c in 0..3 {
                    next[x][c] += errors[c] * (5.0 / 16.0);
                }
                // Down-right: 1/16.
                if x + 1 < width {
                    for c in 0..3 {
                        next[x + 1][c] += errors[c] * (1.0 / 16.0);
                    }
                }
            }
        }
        std::mem::swap(&mut current, &mut next);
        for e in next.iter_mut() {
            *e = [0.0; 3];
        }
    }
    Ok(out)
}

/// Tile-partitioned diffusion.
///
/// The tile plan defines which tile *owns* each output sample; workers never
/// change the raster definition.  The Floyd–Steinberg dependency graph for tile
/// (row, col) is `(row, col-1), (row-1, col-1), (row-1, col), (row-1, col+1)`,
/// and a row-major walk visits every pixel in exactly whole-image raster order,
/// so the canonical cross-tile state is the whole-image scan state.  We reuse
/// [`floyd_steinberg_scan`] with the tile overlay so the two paths cannot drift.
fn quantize_rgb_floyd_steinberg_tiled(
    image: &Image,
    q: Quantizer,
    plan: &TilePlan,
    workers: usize,
    failures: &FailureSchedule,
) -> Result<Vec<[u16; 3]>> {
    let width = image.width();
    let _ = workers; // worker count cannot change the raster definition
    let mut owner = vec![0usize; image.len()];
    for tile in &plan.tiles {
        for y in tile.core.y..tile.core.bottom() {
            for x in tile.core.x..tile.core.right() {
                owner[y * width + x] = tile.id;
            }
        }
    }
    floyd_steinberg_scan(image, q, Some(&owner), Some(failures))
}

/// Quantize alpha exactly like the undithered encoder.  Dithering must never
/// perturb alpha, so this is deliberately independent of [`DitherMode`].
pub fn quantize_alpha(image: &Image, precision: Precision) -> Result<Vec<u16>> {
    match precision {
        Precision::U8 => Ok(image.pixels().iter().map(|p| quantize_u8(p.a) as u16).collect()),
        Precision::U16 => Ok(image.pixels().iter().map(|p| quantize_u16(p.a)).collect()),
        Precision::F32 => Err(ColorPipeError::Encode(
            "portable pixmaps do not support f32 samples".into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixel::Rgba;

    fn ramp(width: usize, height: usize) -> Image {
        let mut pixels = Vec::new();
        for y in 0..height {
            for x in 0..width {
                pixels.push(Rgba::new(
                    (x * 7 % 13) as f32 / 12.0,
                    (y * 5 % 11) as f32 / 10.0,
                    0.5 + 0.003 * (x + y) as f32,
                    (x * 3 % 9) as f32 / 8.0,
                ));
            }
        }
        Image::from_pixels(width, height, pixels).unwrap()
    }

    #[test]
    fn off_matches_legacy_rounding() {
        let image = ramp(9, 7);
        let rgb = quantize_rgb(&image, Precision::U8, DitherMode::Off).unwrap();
        for (i, p) in image.pixels().iter().enumerate() {
            assert_eq!(rgb[i], [quantize_u8(p.r) as u16, quantize_u8(p.g) as u16, quantize_u8(p.b) as u16]);
        }
    }

    #[test]
    fn diffusion_is_worker_and_tile_invariant() {
        let image = ramp(19, 13);
        let scalar = quantize_rgb(&image, Precision::U8, DitherMode::FloydSteinberg).unwrap();
        for (tw, th, workers) in [(4, 3, 1), (7, 5, 3), (1, 1, 8)] {
            let tiled = quantize_rgb_tiled(&image, Precision::U8, DitherMode::FloydSteinberg, tw, th, workers, FailureSchedule::default()).unwrap();
            assert_eq!(tiled, scalar);
        }
    }

    #[test]
    fn diffusion_changes_integer_output_but_keeps_average() {
        let image = ramp(16, 16);
        let plain = quantize_rgb(&image, Precision::U8, DitherMode::Off).unwrap();
        let dither = quantize_rgb(&image, Precision::U8, DitherMode::FloydSteinberg).unwrap();
        assert_ne!(plain, dither);
        let sum_plain: u64 = plain.iter().map(|p| p.iter().map(|&v| v as u64).sum::<u64>()).sum();
        let sum_dither: u64 = dither.iter().map(|p| p.iter().map(|&v| v as u64).sum::<u64>()).sum();
        let diff = sum_plain as i64 - sum_dither as i64;
        assert!(diff.abs() < (plain.len() as i64) * 3, "mean should be preserved, diff={diff}");
    }

    #[test]
    fn failure_discards_state_and_retry_is_clean() {
        let image = ramp(12, 10);
        let clean = quantize_rgb_tiled(&image, Precision::U8, DitherMode::FloydSteinberg, 4, 4, 2, FailureSchedule::default()).unwrap();
        let failed = quantize_rgb_tiled(&image, Precision::U8, DitherMode::FloydSteinberg, 4, 4, 2, FailureSchedule { fail_before_tiles: vec![1, 3] });
        assert!(matches!(failed, Err(ColorPipeError::InjectedFailure { tile_id: 1 })));
        let retry = quantize_rgb_tiled(&image, Precision::U8, DitherMode::FloydSteinberg, 4, 4, 2, FailureSchedule::default()).unwrap();
        assert_eq!(retry, clean);
        // Off honors failure injection too, and a clean Off run is still plain rounding.
        let off = quantize_rgb_tiled(&image, Precision::U8, DitherMode::Off, 4, 4, 2, FailureSchedule { fail_before_tiles: vec![2] });
        assert!(matches!(off, Err(ColorPipeError::InjectedFailure { tile_id: 2 })));
        let off_clean = quantize_rgb_tiled(&image, Precision::U8, DitherMode::Off, 4, 4, 2, FailureSchedule::default()).unwrap();
        assert_eq!(off_clean, quantize_rgb(&image, Precision::U8, DitherMode::Off).unwrap());
    }

    #[test]
    fn f32_precision_is_rejected_for_integer_dither() {
        assert!(quantize_rgb(&ramp(2, 2), Precision::F32, DitherMode::Off).is_err());
        assert!(quantize_rgb(&ramp(2, 2), Precision::F32, DitherMode::FloydSteinberg).is_err());
    }
}
