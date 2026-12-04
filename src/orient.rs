//! Stored-versus-display orientation for source rasters.
//!
//! Some inputs are already stored in the orientation they should be shown in;
//! others need a quarter turn (or a reflection) before any rendering happens.
//! [`Orientation`] names that mapping. It is metadata about the raster, not a
//! color operation: rotating a straight-alpha or premultiplied image preserves
//! the association of every color component with its alpha value, so a fully
//! transparent pixel keeps its hidden color out of the compositor either way.
//!
//! Once an orientation is applied, the image width and height are swapped for
//! quarter turns, and every local coordinate is read through the mapping in
//! [`Orientation::source_coord`]. Border sampling (clamp, mirror, transparent)
//! is evaluated against the oriented frame, so a mirrored halo reflects the
//! rotated picture rather than the stored one.

/// How a stored raster must be transformed to reach display orientation.
///
/// The variants describe the transformation applied to the stored pixels.
/// `Rotate90` is a clockwise quarter turn as seen by a viewer of the stored
/// raster.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, PartialOrd, Ord, Hash)]
pub enum Orientation {
    /// The raster is already stored in display orientation.
    #[default]
    None,
    /// Quarter turn clockwise: a stored `w x h` raster displays as `h x w`.
    Rotate90,
    /// Half turn: dimensions are unchanged.
    Rotate180,
    /// Quarter turn counter-clockwise: a stored `w x h` raster displays as `h x w`.
    Rotate270,
    /// Mirror left-to-right: dimensions are unchanged.
    FlipHorizontal,
    /// Mirror top-to-bottom: dimensions are unchanged.
    FlipVertical,
}

impl Orientation {
    /// Returns the display dimensions for a stored raster of `width x height`.
    pub fn rotated_size(self, width: usize, height: usize) -> (usize, usize) {
        match self {
            Self::None | Self::Rotate180 | Self::FlipHorizontal | Self::FlipVertical => (width, height),
            Self::Rotate90 | Self::Rotate270 => (height, width),
        }
    }

    /// Maps a display coordinate `(x, y)` back to the stored raster.
    ///
    /// `width` and `height` are the *stored* dimensions; `(x, y)` is expressed
    /// in the oriented frame whose size is given by [`Self::rotated_size`].
    /// The caller must keep `(x, y)` inside that oriented frame.
    pub fn source_coord(self, x: usize, y: usize, width: usize, height: usize) -> (usize, usize) {
        match self {
            Self::None => (x, y),
            Self::Rotate90 => (y, height - 1 - x),
            Self::Rotate180 => (width - 1 - x, height - 1 - y),
            Self::Rotate270 => (width - 1 - y, x),
            Self::FlipHorizontal => (width - 1 - x, y),
            Self::FlipVertical => (x, height - 1 - y),
        }
    }

    /// True when applying the orientation exchanges the two dimensions.
    pub fn swaps_dimensions(self) -> bool {
        matches!(self, Self::Rotate90 | Self::Rotate270)
    }

    /// Wire tag used by the render configuration.
    pub fn tag(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Rotate90 => 1,
            Self::Rotate180 => 2,
            Self::Rotate270 => 3,
            Self::FlipHorizontal => 4,
            Self::FlipVertical => 5,
        }
    }

    pub fn from_tag(tag: u8) -> crate::error::Result<Self> {
        match tag {
            0 => Ok(Self::None),
            1 => Ok(Self::Rotate90),
            2 => Ok(Self::Rotate180),
            3 => Ok(Self::Rotate270),
            4 => Ok(Self::FlipHorizontal),
            5 => Ok(Self::FlipVertical),
            v => Err(crate::error::ColorPipeError::Decode(format!("invalid orientation tag {v}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quarter_turns_swap_dimensions() {
        assert_eq!(Orientation::Rotate90.rotated_size(3, 2), (2, 3));
        assert_eq!(Orientation::Rotate270.rotated_size(3, 2), (2, 3));
        assert_eq!(Orientation::Rotate180.rotated_size(3, 2), (3, 2));
        assert_eq!(Orientation::FlipHorizontal.rotated_size(3, 2), (3, 2));
    }

    #[test]
    fn clockwise_turn_maps_corners() {
        // Stored 2x3: (0,0)=a (1,0)=b / (0,1)=c (1,1)=d / (0,2)=e (1,2)=f.
        // Clockwise display is 3x2 reading e c a / f d b.
        assert_eq!(Orientation::Rotate90.source_coord(0, 0, 2, 3), (0, 2));
        assert_eq!(Orientation::Rotate90.source_coord(1, 0, 2, 3), (0, 1));
        assert_eq!(Orientation::Rotate90.source_coord(2, 0, 2, 3), (0, 0));
        assert_eq!(Orientation::Rotate90.source_coord(0, 1, 2, 3), (1, 2));
        assert_eq!(Orientation::Rotate90.source_coord(2, 1, 2, 3), (1, 0));
    }

    #[test]
    fn counter_clockwise_turn_maps_corners() {
        assert_eq!(Orientation::Rotate270.source_coord(0, 0, 2, 3), (1, 0));
        assert_eq!(Orientation::Rotate270.source_coord(2, 1, 2, 3), (0, 2));
    }
}
