//! Recoverable, binding-checked receipts for deterministic tile rendering.
//!
//! A receipt is a durable record of one *generation* of a tile render.  A
//! generation is fully identified by a [`JobBinding`] that covers every input
//! that can change a tile core:
//!
//! * the canonical v2 [`RenderConfig`] bytes (configuration, including tile
//!   size, halo, border, profiles and precision);
//! * the exact input image pixels (CRC32 + FNV-1a64 over their little-endian
//!   `f32` bit patterns);
//! * the canonical [`TilePlan`] (dimensions, tile grid, every core/sample
//!   rectangle and halo offsets);
//! * the pixel kernel identity ([`KernelKey`]);
//! * the border mode and all scalar geometry.
//!
//! Each completed tile core is persisted as its own checksummed record and is
//! published atomically.  On resume every stored core is decoded and verified
//! (envelope CRC, payload CRC, exact plan identity, payload length and pixel
//! validity); only cores that pass are reused.  Anything unverifiable is
//! discarded and re-rendered.
//!
//! Generations live in content-addressed directories
//! `<root>/jobs/<job-id>/`.  Changing tile size, halo, configuration or input
//! pixels computes a different [`JobId`], so an old receipt can never be read
//! or overwritten by the new generation: failed-tile reruns only ever write
//! their own tile file inside their own generation directory.
//!
//! Assembly always iterates [`TilePlan::tiles`] in stable id order, so a
//! resumed render is pixel-for-pixel identical to a single complete render and
//! returns the same commit order (`0..tile_count`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::{self, Display, Formatter};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use crate::config::{crc32, RenderConfig};
use crate::error::{ColorPipeError, Result};
use crate::pixel::{Image, Rgba};
use crate::tile::{
    render_tile, BorderMode, FailureSchedule, KernelKey, PixelKernel, Rect, TilePlan, TileResult,
    TileSpec,
};

const BINDING_MAGIC: &[u8; 4] = b"CPJB";
const HEADER_MAGIC: &[u8; 4] = b"CPJH";
const CORE_MAGIC: &[u8; 4] = b"CPTC";
const COMMIT_MAGIC: &[u8; 4] = b"CPCM";
const PLAN_MAGIC: &[u8; 4] = b"CPPL";
const FORMAT_VERSION: u8 = 1;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn receipt_error(msg: impl Into<String>) -> ColorPipeError {
    ColorPipeError::Receipt(msg.into())
}

fn io_error(err: std::io::Error) -> ColorPipeError {
    ColorPipeError::Receipt(format!("filesystem receipt operation failed: {err}"))
}

/// FNV-1a 64-bit non-cryptographic fingerprint used for the content-addressed
/// generation id.  The crate already ships CRC32 for integrity checks; FNV
/// gives a collision-resistant-enough 64-bit namespace id and a second
/// independent pixel/plan fingerprint.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &byte in bytes {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Serialize an image's pixels as the exact little-endian `f32` bit stream
/// used by the engine receipt checksum.  Bit-preserving serialization means a
/// stored core decodes back to the identical [`Rgba`] values.
pub fn pixel_bit_bytes(image: &Image) -> Vec<u8> {
    let mut out = Vec::with_capacity(image.len() * 16);
    for pixel in image.pixels() {
        for value in [pixel.r, pixel.g, pixel.b, pixel.a] {
            out.extend_from_slice(&value.to_bits().to_le_bytes());
        }
    }
    out
}

/// CRC32 of an image's raw `f32` pixel bits (matches the engine's output
/// `pixel_crc32` serialization).
pub fn pixel_bit_crc32(image: &Image) -> u32 {
    crc32(&pixel_bit_bytes(image))
}

fn put_u8(out: &mut Vec<u8>, value: u8) {
    out.push(value);
}

fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_rect(out: &mut Vec<u8>, rect: Rect) {
    put_u64(out, rect.x as u64);
    put_u64(out, rect.y as u64);
    put_u64(out, rect.width as u64);
    put_u64(out, rect.height as u64);
}

/// Canonical, versioned serialization of a [`TilePlan`], including every tile
/// core/sample rectangle and halo offset.
pub fn encode_plan_canonical(plan: &TilePlan) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 + plan.tiles.len() * 48);
    out.extend_from_slice(PLAN_MAGIC);
    put_u8(&mut out, FORMAT_VERSION);
    put_u64(&mut out, plan.image_width as u64);
    put_u64(&mut out, plan.image_height as u64);
    put_u64(&mut out, plan.tile_width as u64);
    put_u64(&mut out, plan.tile_height as u64);
    put_u64(&mut out, plan.halo as u64);
    put_u64(&mut out, plan.tiles.len() as u64);
    for tile in &plan.tiles {
        put_u64(&mut out, tile.id as u64);
        put_rect(&mut out, tile.core);
        put_rect(&mut out, tile.sample);
        put_u64(&mut out, tile.core_offset_x as u64);
        put_u64(&mut out, tile.core_offset_y as u64);
    }
    out
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| receipt_error("receipt cursor overflow"))?;
        if end > self.bytes.len() {
            return Err(receipt_error("truncated receipt record"));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn exhausted(&self) -> bool {
        self.pos == self.bytes.len()
    }
}

/// Content-addressed identifier of a render generation (16 lowercase hex
/// characters on disk).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct JobId(pub u64);

impl JobId {
    pub fn from_hash(hash: u64) -> Self {
        Self(hash)
    }

    pub fn value(self) -> u64 {
        self.0
    }
}

impl Display for JobId {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

impl FromStr for JobId {
    type Err = ColorPipeError;

    fn from_str(s: &str) -> Result<Self> {
        u64::from_str_radix(s, 16)
            .map(JobId)
            .map_err(|_| receipt_error(format!("invalid receipt job id {s:?}")))
    }
}

/// The complete binding of one render generation.  Two renders may share a
/// receipt namespace only when every field compares equal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobBinding {
    pub version: u8,
    pub config_crc32: u32,
    /// Exact canonical `RenderConfig::encode_v2()` bytes.
    pub config_blob: Vec<u8>,
    pub input_crc32: u32,
    pub input_fnv64: u64,
    pub input_pixel_count: u64,
    pub plan_crc32: u32,
    pub plan_fnv64: u64,
    /// Exact canonical [`encode_plan_canonical`] bytes.
    pub plan_bytes: Vec<u8>,
    pub kernel: KernelKey,
    pub border: BorderMode,
    pub image_width: usize,
    pub image_height: usize,
    pub tile_width: usize,
    pub tile_height: usize,
    pub halo: usize,
    pub tile_count: usize,
}

impl JobBinding {
    /// Build the binding for an engine render.  Validates the config and the
    /// image/plan dimension agreement, then fingerprints all three required
    /// inputs: configuration, input pixels and tile plan (plus kernel).
    pub fn new(
        config: &RenderConfig,
        image: &Image,
        plan: &TilePlan,
        kernel: &dyn PixelKernel,
    ) -> Result<Self> {
        config.validate()?;
        if image.width() != plan.image_width || image.height() != plan.image_height {
            return Err(ColorPipeError::Render(
                "plan dimensions do not match image".into(),
            ));
        }
        if config.tile_width != plan.tile_width
            || config.tile_height != plan.tile_height
            || config.halo != plan.halo
        {
            return Err(ColorPipeError::InvalidConfig(
                "config tile geometry does not match the tile plan".into(),
            ));
        }
        let config_blob = config.encode_v2()?;
        let pixel_bytes = pixel_bit_bytes(image);
        let plan_bytes = encode_plan_canonical(plan);
        Ok(Self {
            version: FORMAT_VERSION,
            config_crc32: crc32(&config_blob),
            config_blob,
            input_crc32: crc32(&pixel_bytes),
            input_fnv64: fnv1a64(&pixel_bytes),
            input_pixel_count: image.len() as u64,
            plan_crc32: crc32(&plan_bytes),
            plan_fnv64: fnv1a64(&plan_bytes),
            plan_bytes,
            kernel: kernel.receipt_key(),
            border: config.border,
            image_width: image.width(),
            image_height: image.height(),
            tile_width: plan.tile_width,
            tile_height: plan.tile_height,
            halo: plan.halo,
            tile_count: plan.tiles.len(),
        })
    }

    /// Canonical deterministic byte stream that is stored in the job header
    /// and hashed to derive the [`JobId`].
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(256 + self.config_blob.len() + self.plan_bytes.len());
        out.extend_from_slice(BINDING_MAGIC);
        put_u8(&mut out, self.version);
        put_u64(&mut out, self.config_blob.len() as u64);
        out.extend_from_slice(&self.config_blob);
        put_u32(&mut out, self.config_crc32);
        put_u64(&mut out, self.image_width as u64);
        put_u64(&mut out, self.image_height as u64);
        put_u64(&mut out, self.input_pixel_count);
        put_u32(&mut out, self.input_crc32);
        put_u64(&mut out, self.input_fnv64);
        put_u64(&mut out, self.plan_bytes.len() as u64);
        out.extend_from_slice(&self.plan_bytes);
        put_u32(&mut out, self.plan_crc32);
        put_u64(&mut out, self.plan_fnv64);
        put_u8(&mut out, self.kernel.tag);
        put_u64(&mut out, self.kernel.radius as u64);
        put_u8(&mut out, self.border.tag());
        put_u64(&mut out, self.tile_width as u64);
        put_u64(&mut out, self.tile_height as u64);
        put_u64(&mut out, self.halo as u64);
        put_u64(&mut out, self.tile_count as u64);
        out
    }

    /// Content-addressed generation id.  Any binding difference (including
    /// tile size or halo) produces a distinct id and therefore a distinct
    /// receipt directory.
    pub fn job_id(&self) -> JobId {
        JobId(fnv1a64(&self.canonical_bytes()))
    }

    /// Recover the original [`RenderConfig`] embedded in this binding.
    pub fn config(&self) -> Result<RenderConfig> {
        RenderConfig::decode(&self.config_blob, self.config_blob.len())
    }

    /// Strictly check that a live render request matches this binding.
    pub fn matches_request(
        &self,
        image: &Image,
        plan: &TilePlan,
        border: BorderMode,
        kernel: &dyn PixelKernel,
    ) -> bool {
        if self.version != FORMAT_VERSION {
            return false;
        }
        if self.image_width != image.width() || self.image_height != image.height() {
            return false;
        }
        if self.tile_width != plan.tile_width
            || self.tile_height != plan.tile_height
            || self.halo != plan.halo
            || self.tile_count != plan.tiles.len()
            || self.border != border
            || self.kernel != kernel.receipt_key()
        {
            return false;
        }
        if self.config_crc32 != crc32(&self.config_blob) {
            return false;
        }
        let pixel_bytes = pixel_bit_bytes(image);
        if self.input_pixel_count != image.len() as u64
            || self.input_crc32 != crc32(&pixel_bytes)
            || self.input_fnv64 != fnv1a64(&pixel_bytes)
        {
            return false;
        }
        let plan_bytes = encode_plan_canonical(plan);
        self.plan_bytes == plan_bytes
            && self.plan_crc32 == crc32(&plan_bytes)
            && self.plan_fnv64 == fnv1a64(&plan_bytes)
    }
}

fn decode_binding(bytes: &[u8]) -> Result<JobBinding> {
    let mut r = Reader::new(bytes);
    if r.take(4)? != BINDING_MAGIC {
        return Err(receipt_error("bad job binding magic"));
    }
    let version = r.u8()?;
    if version != FORMAT_VERSION {
        return Err(receipt_error(format!(
            "unsupported job binding version {version}"
        )));
    }
    let config_len = r.u64()? as usize;
    let config_blob = r.take(config_len)?.to_vec();
    let config_crc32 = r.u32()?;
    let image_width = r.u64()? as usize;
    let image_height = r.u64()? as usize;
    let input_pixel_count = r.u64()?;
    let input_crc32 = r.u32()?;
    let input_fnv64 = r.u64()?;
    let plan_len = r.u64()? as usize;
    let plan_bytes = r.take(plan_len)?.to_vec();
    let plan_crc32 = r.u32()?;
    let plan_fnv64 = r.u64()?;
    let kernel_tag = r.u8()?;
    let kernel_radius = r.u64()? as usize;
    let border_tag = r.u8()?;
    let tile_width = r.u64()? as usize;
    let tile_height = r.u64()? as usize;
    let halo = r.u64()? as usize;
    let tile_count = r.u64()? as usize;
    if !r.exhausted() {
        return Err(receipt_error("trailing bytes in job binding"));
    }
    Ok(JobBinding {
        version,
        config_crc32,
        config_blob,
        input_crc32,
        input_fnv64,
        input_pixel_count,
        plan_crc32,
        plan_fnv64,
        plan_bytes,
        kernel: KernelKey {
            tag: kernel_tag,
            radius: kernel_radius,
        },
        border: BorderMode::from_tag(border_tag)?,
        image_width,
        image_height,
        tile_width,
        tile_height,
        halo,
        tile_count,
    })
}

/// Encode the job header envelope (binding bytes + envelope CRC32).
pub fn encode_header(binding: &JobBinding) -> Vec<u8> {
    let body = binding.canonical_bytes();
    let mut out = Vec::with_capacity(body.len() + 13);
    out.extend_from_slice(HEADER_MAGIC);
    put_u8(&mut out, FORMAT_VERSION);
    put_u64(&mut out, body.len() as u64);
    out.extend_from_slice(&body);
    let crc = crc32(&out);
    put_u32(&mut out, crc);
    out
}

/// Decode and integrity-check a job header envelope.
pub fn decode_header(bytes: &[u8]) -> Result<JobBinding> {
    if bytes.len() < 4 + 1 + 8 + 4 {
        return Err(receipt_error("truncated receipt header"));
    }
    let payload_end = bytes.len() - 4;
    let expected = u32::from_le_bytes(bytes[payload_end..].try_into().unwrap());
    if crc32(&bytes[..payload_end]) != expected {
        return Err(receipt_error("receipt header checksum mismatch"));
    }
    let mut r = Reader::new(&bytes[..payload_end]);
    if r.take(4)? != HEADER_MAGIC {
        return Err(receipt_error("bad receipt header magic"));
    }
    let version = r.u8()?;
    if version != FORMAT_VERSION {
        return Err(receipt_error(format!(
            "unsupported receipt header version {version}"
        )));
    }
    let body_len = r.u64()? as usize;
    let body = r.take(body_len)?;
    if !r.exhausted() {
        return Err(receipt_error("trailing bytes in receipt header"));
    }
    decode_binding(body)
}

/// A verified persisted tile core.
#[derive(Debug, Clone, PartialEq)]
pub struct CoreRecord {
    pub tile_id: usize,
    pub spec: TileSpec,
    pub pixels: Vec<Rgba>,
    pub payload_crc32: u32,
}

impl CoreRecord {
    /// Reconstruct the engine tile result for assembly.
    pub fn into_tile_result(self) -> TileResult {
        TileResult {
            id: self.spec.id,
            core: self.spec.core,
            pixels: self.pixels,
        }
    }
}

/// Encode one tile core record.  The payload is the raw little-endian `f32`
/// pixel stream; both the payload and the whole envelope carry CRC32s.
pub fn encode_core(spec: &TileSpec, pixels: &[Rgba]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(pixels.len() * 16);
    for pixel in pixels {
        for value in [pixel.r, pixel.g, pixel.b, pixel.a] {
            put_u32(&mut payload, value.to_bits());
        }
    }
    let payload_crc = crc32(&payload);
    let mut out = Vec::with_capacity(128 + payload.len() + 4);
    out.extend_from_slice(CORE_MAGIC);
    put_u8(&mut out, FORMAT_VERSION);
    put_u64(&mut out, spec.id as u64);
    put_rect(&mut out, spec.core);
    put_rect(&mut out, spec.sample);
    put_u64(&mut out, spec.core_offset_x as u64);
    put_u64(&mut out, spec.core_offset_y as u64);
    put_u64(&mut out, pixels.len() as u64);
    put_u32(&mut out, payload_crc);
    put_u64(&mut out, payload.len() as u64);
    out.extend_from_slice(&payload);
    let envelope_crc = crc32(&out);
    put_u32(&mut out, envelope_crc);
    out
}

/// Decode a core record and verify it against the expected plan tile.
///
/// Every failure (bad envelope, checksum mismatch, shape/length mismatch,
/// plan identity mismatch or invalid pixel values) returns an error; the
/// resume orchestrator treats such a core as unverified and re-renders it.
pub fn decode_core(bytes: &[u8], expected: &TileSpec) -> Result<CoreRecord> {
    if bytes.len() < 4 + 1 + 8 + 4 * 4 * 2 + 16 + 8 + 4 {
        return Err(receipt_error("truncated core record"));
    }
    let payload_end = bytes.len() - 4;
    let envelope_expected = u32::from_le_bytes(bytes[payload_end..].try_into().unwrap());
    if crc32(&bytes[..payload_end]) != envelope_expected {
        return Err(receipt_error("core record envelope checksum mismatch"));
    }
    let mut r = Reader::new(&bytes[..payload_end]);
    if r.take(4)? != CORE_MAGIC {
        return Err(receipt_error("bad core record magic"));
    }
    let version = r.u8()?;
    if version != FORMAT_VERSION {
        return Err(receipt_error(format!(
            "unsupported core record version {version}"
        )));
    }
    let tile_id = r.u64()? as usize;
    let core = Rect {
        x: r.u64()? as usize,
        y: r.u64()? as usize,
        width: r.u64()? as usize,
        height: r.u64()? as usize,
    };
    let sample = Rect {
        x: r.u64()? as usize,
        y: r.u64()? as usize,
        width: r.u64()? as usize,
        height: r.u64()? as usize,
    };
    let core_offset_x = r.u64()? as usize;
    let core_offset_y = r.u64()? as usize;
    let pixel_count = r.u64()? as usize;
    let payload_crc32 = r.u32()?;
    let payload_len = r.u64()? as usize;
    let payload = r.take(payload_len)?;
    if !r.exhausted() {
        return Err(receipt_error("trailing bytes in core record"));
    }
    if tile_id != expected.id {
        return Err(receipt_error(format!(
            "core record tile id {tile_id} does not match plan id {}",
            expected.id
        )));
    }
    let spec = TileSpec {
        id: tile_id,
        core,
        sample,
        core_offset_x,
        core_offset_y,
    };
    if &spec != expected {
        return Err(receipt_error(
            "core record tile geometry does not match the tile plan",
        ));
    }
    let expected_payload = pixel_count
        .checked_mul(16)
        .ok_or_else(|| receipt_error("core payload size overflow"))?;
    if payload.len() != expected_payload || payload_len != expected_payload {
        return Err(receipt_error(
            "core payload length does not match core dimensions",
        ));
    }
    if crc32(payload) != payload_crc32 {
        return Err(receipt_error("core payload checksum mismatch"));
    }
    let mut pixels = Vec::with_capacity(pixel_count);
    for chunk in payload.chunks_exact(16) {
        let mut components = [0u32; 4];
        for (i, word) in components.iter_mut().enumerate() {
            let start = i * 4;
            *word = u32::from_le_bytes(chunk[start..start + 4].try_into().unwrap());
        }
        let pixel = Rgba::new(
            f32::from_bits(components[0]),
            f32::from_bits(components[1]),
            f32::from_bits(components[2]),
            f32::from_bits(components[3]),
        );
        pixel.validate()?;
        pixels.push(pixel);
    }
    Ok(CoreRecord {
        tile_id,
        spec,
        pixels,
        payload_crc32,
    })
}

/// Durable commit marker: the stable-id commit order and the final output
/// checksum for a completed generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommitRecord {
    pub job: JobId,
    pub committed: Vec<usize>,
    pub output_crc32: u32,
}

pub fn encode_commit(record: &CommitRecord) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 + record.committed.len() * 8);
    out.extend_from_slice(COMMIT_MAGIC);
    put_u8(&mut out, FORMAT_VERSION);
    put_u64(&mut out, record.job.0);
    put_u64(&mut out, record.committed.len() as u64);
    for id in &record.committed {
        put_u64(&mut out, *id as u64);
    }
    put_u32(&mut out, record.output_crc32);
    let crc = crc32(&out);
    put_u32(&mut out, crc);
    out
}

pub fn decode_commit(bytes: &[u8]) -> Result<CommitRecord> {
    if bytes.len() < 4 + 1 + 8 + 8 + 4 + 4 {
        return Err(receipt_error("truncated commit record"));
    }
    let payload_end = bytes.len() - 4;
    let expected = u32::from_le_bytes(bytes[payload_end..].try_into().unwrap());
    if crc32(&bytes[..payload_end]) != expected {
        return Err(receipt_error("commit record checksum mismatch"));
    }
    let mut r = Reader::new(&bytes[..payload_end]);
    if r.take(4)? != COMMIT_MAGIC {
        return Err(receipt_error("bad commit record magic"));
    }
    let version = r.u8()?;
    if version != FORMAT_VERSION {
        return Err(receipt_error(format!(
            "unsupported commit record version {version}"
        )));
    }
    let job = JobId(r.u64()?);
    let count = r.u64()? as usize;
    let mut committed = Vec::with_capacity(count);
    for _ in 0..count {
        committed.push(r.u64()? as usize);
    }
    let output_crc32 = r.u32()?;
    if !r.exhausted() {
        return Err(receipt_error("trailing bytes in commit record"));
    }
    Ok(CommitRecord {
        job,
        committed,
        output_crc32,
    })
}

/// Storage backend for receipt bytes.  The filesystem implementation is the
/// production durable store; the in-memory implementation and decorators are
/// useful for tests and crash simulation.
pub trait ReceiptBackend: Send + Sync {
    fn header_bytes(&self, job: JobId) -> Result<Option<Vec<u8>>>;
    fn put_header_bytes(&self, job: JobId, bytes: Vec<u8>) -> Result<()>;
    fn core_bytes(&self, job: JobId, tile_id: usize) -> Result<Option<Vec<u8>>>;
    fn put_core_bytes(&self, job: JobId, tile_id: usize, bytes: Vec<u8>) -> Result<()>;
    fn list_core_ids(&self, job: JobId) -> Result<Vec<usize>>;
    fn commit_bytes(&self, job: JobId) -> Result<Option<Vec<u8>>>;
    fn put_commit_bytes(&self, job: JobId, bytes: Vec<u8>) -> Result<()>;
}

fn read_if_exists(path: &Path) -> Result<Option<Vec<u8>>> {
    match fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(io_error(err)),
    }
}

/// Durable filesystem receipt store.
///
/// Layout (all writes are temp-file + fsync + atomic rename):
///
/// ```text
/// <root>/jobs/<job-id>/header.bin
/// <root>/jobs/<job-id>/tiles/<tile-id:08x>.core
/// <root>/jobs/<job-id>/commit.bin
/// ```
pub struct ReceiptStore {
    root: PathBuf,
}

impl ReceiptStore {
    /// Open (and create) a receipt store rooted at `root`.
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        fs::create_dir_all(&root).map_err(io_error)?;
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn job_dir(&self, job: JobId) -> PathBuf {
        self.root.join("jobs").join(job.to_string())
    }

    pub fn binding_dir(&self, binding: &JobBinding) -> PathBuf {
        self.job_dir(binding.job_id())
    }

    fn header_path(&self, job: JobId) -> PathBuf {
        self.job_dir(job).join("header.bin")
    }

    fn tiles_dir(&self, job: JobId) -> PathBuf {
        self.job_dir(job).join("tiles")
    }

    fn core_path(&self, job: JobId, tile_id: usize) -> PathBuf {
        self.tiles_dir(job).join(format!("{tile_id:08x}.core"))
    }

    fn commit_path(&self, job: JobId) -> PathBuf {
        self.job_dir(job).join("commit.bin")
    }

    /// List every generation directory id currently in the store.
    pub fn list_job_ids(&self) -> Result<Vec<JobId>> {
        let jobs_dir = self.root.join("jobs");
        let Ok(entries) = fs::read_dir(&jobs_dir) else {
            return Ok(Vec::new());
        };
        let mut ids = Vec::new();
        for entry in entries {
            let entry = entry.map_err(io_error)?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Ok(id) = JobId::from_str(&name) {
                ids.push(id);
            }
        }
        ids.sort();
        Ok(ids)
    }

    /// Delete one generation's complete receipt directory (explicit
    /// invalidation/garbage collection).
    pub fn remove_job(&self, job: JobId) -> Result<()> {
        match fs::remove_dir_all(self.job_dir(job)) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(io_error(err)),
        }
    }

    /// Delete the receipt generation bound to `binding`.
    pub fn remove_binding(&self, binding: &JobBinding) -> Result<()> {
        self.remove_job(binding.job_id())
    }

    /// Load and verify a generation header.
    pub fn load_binding(&self, job: JobId) -> Result<Option<JobBinding>> {
        match self.header_bytes(job)? {
            Some(bytes) => Ok(Some(decode_header(&bytes)?)),
            None => Ok(None),
        }
    }

    /// Load and verify the durable commit marker for a generation.
    pub fn read_commit(&self, job: JobId) -> Result<Option<CommitRecord>> {
        match self.commit_bytes(job)? {
            Some(bytes) => Ok(Some(decode_commit(&bytes)?)),
            None => Ok(None),
        }
    }

    /// High-level core write used by direct callers and drivers.
    pub fn write_core_result(
        &self,
        binding: &JobBinding,
        spec: &TileSpec,
        result: &TileResult,
    ) -> Result<()> {
        self.put_core_bytes(binding.job_id(), spec.id, encode_core(spec, &result.pixels))
    }

    /// High-level verified core read.  Returns `Ok(None)` when missing or when
    /// the stored core fails verification (callers re-render).
    pub fn read_verified_core(
        &self,
        binding: &JobBinding,
        spec: &TileSpec,
    ) -> Result<Option<TileResult>> {
        match self.core_bytes(binding.job_id(), spec.id)? {
            None => Ok(None),
            Some(bytes) => match decode_core(&bytes, spec) {
                Ok(record) => Ok(Some(record.into_tile_result())),
                Err(_) => Ok(None),
            },
        }
    }
}

impl ReceiptBackend for ReceiptStore {
    fn header_bytes(&self, job: JobId) -> Result<Option<Vec<u8>>> {
        read_if_exists(&self.header_path(job))
    }

    fn put_header_bytes(&self, job: JobId, bytes: Vec<u8>) -> Result<()> {
        atomic_write(&self.header_path(job), &bytes)
    }

    fn core_bytes(&self, job: JobId, tile_id: usize) -> Result<Option<Vec<u8>>> {
        read_if_exists(&self.core_path(job, tile_id))
    }

    fn put_core_bytes(&self, job: JobId, tile_id: usize, bytes: Vec<u8>) -> Result<()> {
        atomic_write(&self.core_path(job, tile_id), &bytes)
    }

    fn list_core_ids(&self, job: JobId) -> Result<Vec<usize>> {
        let dir = self.tiles_dir(job);
        let Ok(entries) = fs::read_dir(&dir) else {
            return Ok(Vec::new());
        };
        let mut ids = Vec::new();
        for entry in entries {
            let entry = entry.map_err(io_error)?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let Some(stem) = name.strip_suffix(".core") else {
                continue; // temp files and unrelated files are ignored
            };
            if stem.is_empty() || !stem.bytes().all(|b| b.is_ascii_hexdigit()) {
                continue;
            }
            if let Ok(id) = u64::from_str_radix(stem, 16) {
                ids.push(id as usize);
            }
        }
        ids.sort_unstable();
        Ok(ids)
    }

    fn commit_bytes(&self, job: JobId) -> Result<Option<Vec<u8>>> {
        read_if_exists(&self.commit_path(job))
    }

    fn put_commit_bytes(&self, job: JobId, bytes: Vec<u8>) -> Result<()> {
        atomic_write(&self.commit_path(job), &bytes)
    }
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(io_error)?;
    }
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "receipt".to_string());
    let tmp = path.with_file_name(format!(
        ".{file_name}.{}.{}.tmp",
        std::process::id(),
        TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    {
        let mut file = File::create(&tmp).map_err(io_error)?;
        file.write_all(bytes).map_err(io_error)?;
        file.sync_all().map_err(io_error)?;
    }
    fs::rename(&tmp, path).map_err(io_error)?;
    // Best-effort directory fsync so the rename itself is durable.
    if let Some(dir) = path.parent() {
        if let Ok(dir_file) = File::open(dir) {
            let _ = dir_file.sync_all();
        }
    }
    Ok(())
}

/// In-memory receipt backend for tests and single-process resume scenarios.
#[derive(Debug, Default)]
pub struct MemoryReceiptStore {
    inner: Mutex<HashMap<JobId, MemoryJob>>,
}

#[derive(Debug, Default)]
struct MemoryJob {
    header: Option<Vec<u8>>,
    cores: BTreeMap<usize, Vec<u8>>,
    commit: Option<Vec<u8>>,
}

impl MemoryReceiptStore {
    pub fn new() -> Self {
        Self::default()
    }
}

impl ReceiptBackend for MemoryReceiptStore {
    fn header_bytes(&self, job: JobId) -> Result<Option<Vec<u8>>> {
        Ok(self
            .inner
            .lock()
            .unwrap()
            .get(&job)
            .and_then(|j| j.header.clone()))
    }

    fn put_header_bytes(&self, job: JobId, bytes: Vec<u8>) -> Result<()> {
        self.inner.lock().unwrap().entry(job).or_default().header = Some(bytes);
        Ok(())
    }

    fn core_bytes(&self, job: JobId, tile_id: usize) -> Result<Option<Vec<u8>>> {
        Ok(self
            .inner
            .lock()
            .unwrap()
            .get(&job)
            .and_then(|j| j.cores.get(&tile_id).cloned()))
    }

    fn put_core_bytes(&self, job: JobId, tile_id: usize, bytes: Vec<u8>) -> Result<()> {
        self.inner
            .lock()
            .unwrap()
            .entry(job)
            .or_default()
            .cores
            .insert(tile_id, bytes);
        Ok(())
    }

    fn list_core_ids(&self, job: JobId) -> Result<Vec<usize>> {
        Ok(self
            .inner
            .lock()
            .unwrap()
            .get(&job)
            .map(|j| j.cores.keys().copied().collect())
            .unwrap_or_default())
    }

    fn commit_bytes(&self, job: JobId) -> Result<Option<Vec<u8>>> {
        Ok(self
            .inner
            .lock()
            .unwrap()
            .get(&job)
            .and_then(|j| j.commit.clone()))
    }

    fn put_commit_bytes(&self, job: JobId, bytes: Vec<u8>) -> Result<()> {
        self.inner.lock().unwrap().entry(job).or_default().commit = Some(bytes);
        Ok(())
    }
}

/// Per-run accounting of a resumable render.  All id vectors are in stable
/// plan order where applicable.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResumeReport {
    pub total_tiles: usize,
    /// Cores loaded from verified receipts and reused.
    pub reused_core_ids: Vec<usize>,
    /// Stored cores that failed verification and were discarded/re-rendered.
    pub rejected_core_ids: Vec<usize>,
    /// Cores computed (or re-computed) during this run.
    pub rendered_core_ids: Vec<usize>,
    /// Final publication order, always the plan's stable id order.
    pub committed_tile_ids: Vec<usize>,
}

impl ResumeReport {
    pub fn reused_count(&self) -> usize {
        self.reused_core_ids.len()
    }

    pub fn rendered_count(&self) -> usize {
        self.rendered_core_ids.len()
    }

    pub fn rejected_count(&self) -> usize {
        self.rejected_core_ids.len()
    }

    /// True when every core came from a verified receipt (no computation).
    pub fn all_cores_reused(&self) -> bool {
        self.reused_core_ids.len() == self.total_tiles && self.rejected_core_ids.is_empty()
    }
}

/// Output of a tile-layer resumable render.
#[derive(Debug)]
pub struct ResumedTileRender {
    pub image: Image,
    pub committed: Vec<usize>,
    pub report: ResumeReport,
    pub binding: JobBinding,
}

enum CoreLoad {
    Missing,
    Verified(TileResult),
    Corrupt,
}

fn load_verified_core<S: ReceiptBackend>(
    store: &S,
    job: JobId,
    spec: &TileSpec,
) -> Result<CoreLoad> {
    match store.core_bytes(job, spec.id)? {
        None => Ok(CoreLoad::Missing),
        Some(bytes) => match decode_core(&bytes, spec) {
            Ok(record) => Ok(CoreLoad::Verified(record.into_tile_result())),
            Err(_) => Ok(CoreLoad::Corrupt),
        },
    }
}

/// Render a tiled image with recoverable per-core receipts.
///
/// Verified cores already present in `store` for `binding` are reused; all
/// other tiles are rendered by the same deterministic worker pool as
/// [`crate::tile::render_tiled`] and each successful core is persisted
/// immediately (atomically) so a later process can resume.  On success the
/// assembled image and `committed` order are exactly those of a single
/// complete [`crate::tile::render_tiled`] call.
pub fn render_tiled_with_receipts<S: ReceiptBackend>(
    image: &Image,
    plan: &TilePlan,
    border: BorderMode,
    kernel: Arc<dyn PixelKernel>,
    workers: usize,
    failures: FailureSchedule,
    binding: &JobBinding,
    store: &S,
) -> Result<ResumedTileRender> {
    if image.width() != plan.image_width || image.height() != plan.image_height {
        return Err(ColorPipeError::Render(
            "plan dimensions do not match image".into(),
        ));
    }
    if workers == 0 {
        return Err(ColorPipeError::InvalidConfig(
            "worker count must be non-zero".into(),
        ));
    }
    if plan.halo < kernel.radius() {
        return Err(ColorPipeError::Render(format!(
            "halo {} is smaller than kernel radius {}",
            plan.halo,
            kernel.radius()
        )));
    }
    plan.validate_cover()?;
    if !binding.matches_request(image, plan, border, kernel.as_ref()) {
        return Err(ColorPipeError::Receipt(
            "receipt binding does not match the current configuration, input pixels, or tile plan"
                .into(),
        ));
    }

    let job = binding.job_id();

    // Open the generation header.  A header that exists must decode and bind
    // to exactly this request; otherwise the store has a conflicting
    // generation and we refuse to touch it.
    match store.header_bytes(job)? {
        Some(bytes) => {
            let stored = decode_header(&bytes)?;
            if &stored != binding {
                return Err(ColorPipeError::Receipt(
                    "receipt generation header conflicts with the computed job binding".into(),
                ));
            }
        }
        None => store.put_header_bytes(job, encode_header(binding))?,
    }

    // Harvest every core that passes verification.
    let mut results: BTreeMap<usize, Result<TileResult>> = BTreeMap::new();
    let mut report = ResumeReport {
        total_tiles: plan.tiles.len(),
        ..Default::default()
    };
    let mut reused_ids: HashSet<usize> = HashSet::new();
    for spec in &plan.tiles {
        match load_verified_core(store, job, spec)? {
            CoreLoad::Missing => {}
            CoreLoad::Verified(result) => {
                report.reused_core_ids.push(spec.id);
                reused_ids.insert(spec.id);
                results.insert(spec.id, Ok(result));
            }
            CoreLoad::Corrupt => {
                report.rejected_core_ids.push(spec.id);
            }
        }
    }

    let pending: Vec<TileSpec> = plan
        .tiles
        .iter()
        .filter(|tile| !reused_ids.contains(&tile.id))
        .cloned()
        .collect();
    report.rendered_core_ids = pending.iter().map(|tile| tile.id).collect();

    // Same queue/worker structure as render_tiled; persistence happens inside
    // the worker immediately after a core is computed.
    let input = Arc::new(image.clone());
    let queue = Arc::new(Mutex::new(pending.into_iter().rev().collect::<Vec<_>>()));
    let results = Arc::new(Mutex::new(results));
    let failures = Arc::new(failures.normalized());

    thread::scope(|scope| {
        for _ in 0..workers.min(plan.tiles.len()).max(1) {
            let input = Arc::clone(&input);
            let queue = Arc::clone(&queue);
            let results = Arc::clone(&results);
            let kernel = Arc::clone(&kernel);
            let failures = Arc::clone(&failures);
            scope.spawn(move || loop {
                let tile = { queue.lock().unwrap().pop() };
                let Some(tile) = tile else { break };
                let outcome = if failures.should_fail(tile.id) {
                    Err(ColorPipeError::InjectedFailure { tile_id: tile.id })
                } else {
                    match render_tile(&input, &tile, border, kernel.as_ref()) {
                        Ok(result) => {
                            let bytes = encode_core(&tile, &result.pixels);
                            match store.put_core_bytes(job, tile.id, bytes) {
                                Ok(()) => Ok(result),
                                Err(err) => Err(err),
                            }
                        }
                        Err(err) => Err(err),
                    }
                };
                results.lock().unwrap().insert(tile.id, outcome);
            });
        }
    });

    let mut map = Arc::try_unwrap(results)
        .map_err(|_| ColorPipeError::Render("worker result ownership leak".into()))?
        .into_inner()
        .unwrap();

    // Commit in stable tile-id/plan order, exactly like the one-shot path.
    let mut output = Image::new(image.width(), image.height(), Rgba::TRANSPARENT)?;
    let mut committed = Vec::with_capacity(plan.tiles.len());
    for tile in &plan.tiles {
        let result = map
            .remove(&tile.id)
            .ok_or_else(|| ColorPipeError::Render(format!("missing tile result {}", tile.id)))??;
        for ly in 0..result.core.height {
            for lx in 0..result.core.width {
                output.set(
                    result.core.x + lx,
                    result.core.y + ly,
                    result.pixels[ly * result.core.width + lx],
                )?;
            }
        }
        committed.push(tile.id);
    }
    report.committed_tile_ids = committed.clone();

    let commit = CommitRecord {
        job,
        committed: committed.clone(),
        output_crc32: pixel_bit_crc32(&output),
    };
    store.put_commit_bytes(job, encode_commit(&commit))?;

    Ok(ResumedTileRender {
        image: output,
        committed,
        report,
        binding: binding.clone(),
    })
}

/// Alias for [`render_tiled_with_receipts`] emphasizing cross-process
/// resume after partial tile completion.
pub fn render_tiled_resumable<S: ReceiptBackend>(
    image: &Image,
    plan: &TilePlan,
    border: BorderMode,
    kernel: Arc<dyn PixelKernel>,
    workers: usize,
    failures: FailureSchedule,
    binding: &JobBinding,
    store: &S,
) -> Result<ResumedTileRender> {
    render_tiled_with_receipts(
        image, plan, border, kernel, workers, failures, binding, store,
    )
}

/// Alias for [`render_tiled_with_receipts`] using the task's "recoverable"
/// vocabulary.
pub fn render_tiled_recoverable<S: ReceiptBackend>(
    image: &Image,
    plan: &TilePlan,
    border: BorderMode,
    kernel: Arc<dyn PixelKernel>,
    workers: usize,
    failures: FailureSchedule,
    binding: &JobBinding,
    store: &S,
) -> Result<ResumedTileRender> {
    render_tiled_with_receipts(
        image, plan, border, kernel, workers, failures, binding, store,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tile::{BoxBlur, IdentityKernel};
    use std::fs;

    fn pattern(width: usize, height: usize) -> Image {
        let mut pixels = Vec::new();
        for y in 0..height {
            for x in 0..width {
                pixels.push(Rgba::new(
                    ((x * 17 + y * 3) % 31) as f32 / 30.0,
                    ((x * 5 + y * 11) % 29) as f32 / 28.0,
                    ((x + y * 7) % 23) as f32 / 22.0,
                    ((x * 2 + y * 3) % 10) as f32 / 9.0,
                ));
            }
        }
        Image::from_pixels(width, height, pixels).unwrap()
    }

    fn temp_root(label: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "colorpipe-receipt-unit-{label}-{}-{}",
            std::process::id(),
            TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn binding_changes_with_config_pixels_plan_and_kernel() {
        let image = pattern(11, 9);
        let plan_a = TilePlan::new(11, 9, 3, 2, 1).unwrap();
        let config_a = RenderConfig {
            tile_width: 3,
            tile_height: 2,
            halo: 1,
            ..Default::default()
        };
        let kernel = Arc::new(BoxBlur { radius: 1 }) as Arc<dyn PixelKernel>;
        let a = JobBinding::new(&config_a, &image, &plan_a, kernel.as_ref()).unwrap();
        assert_eq!(a.job_id(), a.job_id());

        // tile size change
        let config_b = RenderConfig {
            tile_width: 4,
            tile_height: 2,
            halo: 1,
            ..config_a.clone()
        };
        let plan_b = TilePlan::new(11, 9, 4, 2, 1).unwrap();
        let b = JobBinding::new(&config_b, &image, &plan_b, kernel.as_ref()).unwrap();
        assert_ne!(a.job_id(), b.job_id());

        // halo change
        let config_c = RenderConfig {
            tile_width: 3,
            tile_height: 2,
            halo: 2,
            ..config_a.clone()
        };
        let plan_c = TilePlan::new(11, 9, 3, 2, 2).unwrap();
        let c = JobBinding::new(&config_c, &image, &plan_c, kernel.as_ref()).unwrap();
        assert_ne!(a.job_id(), c.job_id());

        // input pixel change
        let mut changed = image.clone();
        changed.pixels_mut()[0] = Rgba::new(0.99, 0.1, 0.2, 0.7);
        let d = JobBinding::new(&config_a, &changed, &plan_a, kernel.as_ref()).unwrap();
        assert_ne!(a.job_id(), d.job_id());

        // kernel change
        let identity = Arc::new(IdentityKernel) as Arc<dyn PixelKernel>;
        let e = JobBinding::new(&config_a, &image, &plan_a, identity.as_ref()).unwrap();
        assert_ne!(a.job_id(), e.job_id());

        // border change (config field)
        let config_f = RenderConfig {
            border: BorderMode::Mirror,
            ..config_a.clone()
        };
        let f = JobBinding::new(&config_f, &image, &plan_a, kernel.as_ref()).unwrap();
        assert_ne!(a.job_id(), f.job_id());

        // canonical round trip
        let bytes = a.canonical_bytes();
        let decoded = decode_binding(&bytes).unwrap();
        assert_eq!(decoded, a);
        assert_eq!(decoded.config().unwrap(), config_a);
    }

    #[test]
    fn core_record_round_trip_and_tamper_detection() {
        let plan = TilePlan::new(6, 4, 3, 2, 0).unwrap();
        let spec = &plan.tiles[2];
        let pixels = vec![Rgba::new(0.1, 0.2, 0.3, 0.9), Rgba::WHITE];
        let bytes = encode_core(spec, &pixels);
        let record = decode_core(&bytes, spec).unwrap();
        assert_eq!(record.pixels, pixels);
        assert_eq!(record.into_tile_result().core, spec.core);

        // flipped payload byte -> checksum failure
        let mut tampered = bytes.clone();
        let idx = tampered.len() - 4 - 20;
        tampered[idx] ^= 0xff;
        assert!(decode_core(&tampered, spec).is_err());

        // truncated -> failure
        assert!(decode_core(&bytes[..bytes.len() - 10], spec).is_err());

        // wrong expected tile -> identity failure
        let other = &plan.tiles[3];
        assert!(decode_core(&bytes, other).is_err());

        // corrupted envelope crc
        let mut bad_crc = bytes.clone();
        let last = bad_crc.len() - 1;
        bad_crc[last] ^= 0x01;
        assert!(decode_core(&bad_crc, spec).is_err());
    }

    #[test]
    fn memory_store_resume_matches_full_render_and_order() {
        let image = pattern(13, 11);
        let config = RenderConfig {
            tile_width: 5,
            tile_height: 4,
            halo: 1,
            workers: 3,
            ..Default::default()
        };
        let plan = TilePlan::new(13, 11, 5, 4, 1).unwrap();
        let kernel = Arc::new(BoxBlur { radius: 1 }) as Arc<dyn PixelKernel>;
        let binding = JobBinding::new(&config, &image, &plan, kernel.as_ref()).unwrap();
        let store = MemoryReceiptStore::new();

        // Full one-shot oracle.
        let (full, full_committed) = crate::tile::render_tiled(
            &image,
            &plan,
            BorderMode::Clamp,
            Arc::clone(&kernel),
            3,
            FailureSchedule::default(),
        )
        .unwrap();

        // First run: tile 2 fails after other cores are persisted.
        let first = render_tiled_with_receipts(
            &image,
            &plan,
            BorderMode::Clamp,
            Arc::clone(&kernel),
            3,
            FailureSchedule {
                fail_before_tiles: vec![2],
            },
            &binding,
            &store,
        );
        assert!(matches!(
            first,
            Err(ColorPipeError::InjectedFailure { tile_id: 2 })
        ));
        let persisted = store.list_core_ids(binding.job_id()).unwrap();
        assert!(!persisted.contains(&2));
        assert!(persisted.len() >= 1);

        // Second run (fresh process equivalent: same durable backend, new call).
        let resumed = render_tiled_with_receipts(
            &image,
            &plan,
            BorderMode::Clamp,
            Arc::clone(&kernel),
            2,
            FailureSchedule::default(),
            &binding,
            &store,
        )
        .unwrap();
        assert_eq!(resumed.image, full);
        assert_eq!(resumed.committed, full_committed);
        assert_eq!(resumed.committed, (0..plan.tiles.len()).collect::<Vec<_>>());
        assert_eq!(resumed.report.reused_core_ids.len(), persisted.len());
        assert!(resumed.report.rendered_core_ids.contains(&2));
        assert!(resumed.report.rejected_core_ids.is_empty());

        // Third run: every core is verified and reused; nothing computed.
        let again = render_tiled_with_receipts(
            &image,
            &plan,
            BorderMode::Clamp,
            kernel,
            4,
            FailureSchedule::default(),
            &binding,
            &store,
        )
        .unwrap();
        assert_eq!(again.image, full);
        assert!(again.report.all_cores_reused());
        assert_eq!(again.report.reused_core_ids.len(), plan.tiles.len());
    }

    #[test]
    fn fs_store_generations_are_isolated_and_corrupt_cores_rebuild() {
        let root = temp_root("iso");
        let store = ReceiptStore::new(&root).unwrap();
        let image = pattern(12, 12);

        let config_a = RenderConfig {
            tile_width: 4,
            tile_height: 4,
            halo: 0,
            workers: 2,
            ..Default::default()
        };
        let plan_a = TilePlan::new(12, 12, 4, 4, 0).unwrap();
        let kernel_id = Arc::new(IdentityKernel) as Arc<dyn PixelKernel>;
        let bind_a = JobBinding::new(&config_a, &image, &plan_a, kernel_id.as_ref()).unwrap();

        let run_a1 = render_tiled_with_receipts(
            &image,
            &plan_a,
            BorderMode::Clamp,
            Arc::clone(&kernel_id),
            2,
            FailureSchedule {
                fail_before_tiles: vec![3],
            },
            &bind_a,
            &store,
        );
        assert!(run_a1.is_err());
        let a_cores = store.list_core_ids(bind_a.job_id()).unwrap();
        assert!(a_cores.len() == plan_a.tiles.len() - 1);

        // Generation B: different tile size + halo -> different directory.
        let config_b = RenderConfig {
            tile_width: 6,
            tile_height: 5,
            halo: 1,
            workers: 2,
            ..Default::default()
        };
        let plan_b = TilePlan::new(12, 12, 6, 5, 1).unwrap();
        let kernel_blur = Arc::new(BoxBlur { radius: 1 }) as Arc<dyn PixelKernel>;
        let bind_b = JobBinding::new(&config_b, &image, &plan_b, kernel_blur.as_ref()).unwrap();
        assert_ne!(bind_a.job_id(), bind_b.job_id());

        let full_b = crate::tile::render_tiled(
            &image,
            &plan_b,
            BorderMode::Clamp,
            Arc::clone(&kernel_blur),
            2,
            FailureSchedule::default(),
        )
        .unwrap();
        let run_b = render_tiled_with_receipts(
            &image,
            &plan_b,
            BorderMode::Clamp,
            kernel_blur,
            2,
            FailureSchedule::default(),
            &bind_b,
            &store,
        )
        .unwrap();
        assert_eq!(run_b.image, full_b.0);
        assert!(run_b.report.reused_core_ids.is_empty());

        // Two generation directories exist; A's files were not touched by B.
        let jobs = store.list_job_ids().unwrap();
        assert_eq!(jobs.len(), 2);
        assert!(jobs.contains(&bind_a.job_id()));
        assert!(jobs.contains(&bind_b.job_id()));
        let a_cores_after_b = store.list_core_ids(bind_a.job_id()).unwrap();
        assert_eq!(a_cores_after_b, a_cores);

        // Corrupt one of A's persisted cores on disk.
        let victim = a_cores[0];
        let path = store.core_path(bind_a.job_id(), victim);
        let mut bytes = fs::read(&path).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0x5a;
        fs::write(&path, bytes).unwrap();

        // Resume A: corrupted core is rejected and re-rendered; output still
        // matches a complete A render exactly.
        let full_a = crate::tile::render_tiled(
            &image,
            &plan_a,
            BorderMode::Clamp,
            Arc::clone(&kernel_id),
            2,
            FailureSchedule::default(),
        )
        .unwrap();
        let resume_a = render_tiled_with_receipts(
            &image,
            &plan_a,
            BorderMode::Clamp,
            kernel_id,
            2,
            FailureSchedule::default(),
            &bind_a,
            &store,
        )
        .unwrap();
        assert_eq!(resume_a.image, full_a.0);
        assert!(resume_a.report.rejected_core_ids.contains(&victim));
        assert!(resume_a.report.rendered_core_ids.contains(&victim));
        assert_eq!(resume_a.committed, full_a.1);

        // Commit marker records the stable order and output crc.
        let commit = store.read_commit(bind_a.job_id()).unwrap().unwrap();
        assert_eq!(
            commit.committed,
            (0..plan_a.tiles.len()).collect::<Vec<_>>()
        );
        assert_eq!(commit.output_crc32, pixel_bit_crc32(&resume_a.image));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn binding_mismatch_is_rejected() {
        let image = pattern(8, 8);
        let plan = TilePlan::new(8, 8, 4, 4, 0).unwrap();
        let config = RenderConfig {
            tile_width: 4,
            tile_height: 4,
            halo: 0,
            ..Default::default()
        };
        let kernel = Arc::new(IdentityKernel) as Arc<dyn PixelKernel>;
        let binding = JobBinding::new(&config, &image, &plan, kernel.as_ref()).unwrap();
        let store = MemoryReceiptStore::new();
        // A binding built for a different plan cannot drive this plan.
        let other_plan = TilePlan::new(8, 8, 2, 2, 0).unwrap();
        let mut wrong = binding.clone();
        wrong.tile_width = 2;
        assert!(!wrong.matches_request(&image, &other_plan, BorderMode::Clamp, kernel.as_ref()));
        let err = render_tiled_with_receipts(
            &image,
            &other_plan,
            BorderMode::Clamp,
            kernel,
            1,
            FailureSchedule::default(),
            &wrong,
            &store,
        );
        assert!(matches!(err, Err(ColorPipeError::Receipt(_))));
    }
}
