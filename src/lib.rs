//! ColorPipe is a small, dependency-free image computation engine.
//!
//! The public contract is explicit about three domains that are often blurred
//! in image software: encoded component values, linear-light RGB values, and
//! alpha representation.  Tiled rendering uses the same operations as whole
//! frame rendering and can therefore be checked against an independent scalar
//! reference.

pub mod codec;
pub mod color;
pub mod composite;
pub mod config;
pub mod engine;
pub mod error;
/// Convenience path for the matrix/TRC ICC input parser
/// (`colorpipe::icc::IccProfile`).
pub mod icc {
    pub use crate::color::icc::{
        parse_icc, parse_icc_color_profile, parse_matrix_trc_icc, IccProfile, IccTrc,
    };
}
pub mod pixel;
pub mod reference;
pub mod tile;

pub use color::{IccProfile, IccTrc, ParametricTrc, TransferFn};
pub use engine::{ColorEngine, RenderReceipt};
pub use error::{ColorPipeError, Result};
