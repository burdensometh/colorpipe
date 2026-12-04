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
pub mod pixel;
pub mod receipt;
pub mod reference;
pub mod tile;

pub use engine::{ColorEngine, RecoveredRender, RenderReceipt};
pub use error::{ColorPipeError, Result};
pub use receipt::{
    decode_commit, decode_core, decode_header, encode_commit, encode_core, encode_header,
    encode_plan_canonical, fnv1a64, pixel_bit_bytes, pixel_bit_crc32, render_tiled_recoverable,
    render_tiled_resumable, render_tiled_with_receipts, CommitRecord, CoreRecord, JobBinding,
    JobId, MemoryReceiptStore, ReceiptBackend, ReceiptStore, ResumedTileRender, ResumeReport,
};
pub use tile::KernelKey;

