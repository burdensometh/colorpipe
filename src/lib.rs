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
pub mod incremental;
pub mod pixel;
pub mod reference;
pub mod tile;

pub use engine::{ColorEngine, RenderReceipt};
pub use error::{ColorPipeError, Result};
pub use incremental::IncrementalRenderer;

