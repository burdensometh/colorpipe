//! `colorpipe-recover` — driver demonstrating recoverable tile receipts
//! across process boundaries.
//!
//! Subcommands:
//!
//! * `once <out.pam> [--tile WxH] [--halo N] [--workers N]`
//!     Complete one-shot render (no receipts); the pixel oracle.
//! * `run <store-dir> <out.pam> [--crash-after N] ...`
//!     Render with durable receipts.  With `--crash-after N`, the process
//!     performs a hard `exit(13)` immediately after the N-th core is
//!     durably persisted, simulating a crash mid-render.
//! * `resume <store-dir> <out.pam> ...`
//!     Open the receipt store in a fresh process, reuse every verified core
//!     and finish the render.
//!
//! The render pipeline mirrors `colorpipe-demo`: synthetic 96x64 gradient,
//! source -> linear working profile, radius-two box blur over receipts,
//! output profile, 16-bit PAM.

use std::env;
use std::process::exit;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use colorpipe::codec::{encode_portable, PortableFormat};
use colorpipe::config::{Precision, RenderConfig};
use colorpipe::pixel::{Image, Rgba};
use colorpipe::receipt::{ReceiptBackend, ReceiptStore};
use colorpipe::tile::{BoxBlur, FailureSchedule};
use colorpipe::ColorEngine;

struct Args {
    positionals: Vec<String>,
    tile: Option<(usize, usize)>,
    halo: Option<usize>,
    workers: Option<usize>,
    crash_after: Option<u64>,
}

fn parse_args(argv: &[String]) -> Result<Args, String> {
    let mut args = Args {
        positionals: Vec::new(),
        tile: None,
        halo: None,
        workers: None,
        crash_after: None,
    };
    let mut iter = argv.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--tile" => {
                let value = iter.next().ok_or("missing value for --tile")?;
                let (w, h) = value
                    .split_once('x')
                    .ok_or_else(|| format!("--tile expects WxH, got {value}"))?;
                let w: usize = w.parse().map_err(|_| format!("invalid tile width {w}"))?;
                let h: usize = h.parse().map_err(|_| format!("invalid tile height {h}"))?;
                args.tile = Some((w, h));
            }
            "--halo" => {
                let value = iter.next().ok_or("missing value for --halo")?;
                args.halo = Some(value.parse().map_err(|_| format!("invalid halo {value}"))?);
            }
            "--workers" => {
                let value = iter.next().ok_or("missing value for --workers")?;
                args.workers = Some(
                    value
                        .parse()
                        .map_err(|_| format!("invalid workers {value}"))?,
                );
            }
            "--crash-after" => {
                let value = iter.next().ok_or("missing value for --crash-after")?;
                args.crash_after = Some(
                    value
                        .parse()
                        .map_err(|_| format!("invalid --crash-after {value}"))?,
                );
            }
            other if other.starts_with("--") => return Err(format!("unknown flag {other}")),
            other => args.positionals.push(other.to_string()),
        }
    }
    Ok(args)
}

fn synthetic_image() -> Image {
    let (width, height) = (96usize, 64usize);
    let mut pixels = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let a = 0.25 + 0.75 * (x as f32 / (width - 1) as f32);
            pixels.push(Rgba::new(
                x as f32 / (width - 1) as f32,
                y as f32 / (height - 1) as f32,
                0.35,
                a,
            ));
        }
    }
    Image::from_pixels(width, height, pixels).expect("synthetic image is valid")
}

fn make_config(args: &Args) -> RenderConfig {
    let (tile_width, tile_height) = args.tile.unwrap_or((24, 20));
    RenderConfig {
        precision: Precision::U16,
        tile_width,
        tile_height,
        halo: args.halo.unwrap_or(2),
        workers: args.workers.unwrap_or(4),
        ..RenderConfig::default()
    }
}

fn render_to_pam(
    engine: &ColorEngine,
    rendered: &Image,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let output = engine.convert_working_to_output(rendered)?;
    Ok(encode_portable(
        &output,
        PortableFormat::Pam,
        Precision::U16,
    )?)
}

/// Backend decorator that hard-exits after `after` durable core writes.
struct CrashStore<S> {
    inner: S,
    after: u64,
    puts: AtomicU64,
}

impl<S: ReceiptBackend> ReceiptBackend for CrashStore<S> {
    fn header_bytes(&self, job: colorpipe::receipt::JobId) -> colorpipe::Result<Option<Vec<u8>>> {
        self.inner.header_bytes(job)
    }
    fn put_header_bytes(
        &self,
        job: colorpipe::receipt::JobId,
        bytes: Vec<u8>,
    ) -> colorpipe::Result<()> {
        self.inner.put_header_bytes(job, bytes)
    }
    fn core_bytes(
        &self,
        job: colorpipe::receipt::JobId,
        tile_id: usize,
    ) -> colorpipe::Result<Option<Vec<u8>>> {
        self.inner.core_bytes(job, tile_id)
    }
    fn put_core_bytes(
        &self,
        job: colorpipe::receipt::JobId,
        tile_id: usize,
        bytes: Vec<u8>,
    ) -> colorpipe::Result<()> {
        self.inner.put_core_bytes(job, tile_id, bytes)?;
        let count = self.puts.fetch_add(1, Ordering::SeqCst) + 1;
        eprintln!(
            "[colorpipe-recover] persisted core tile {tile_id} ({count}/{})",
            self.after
        );
        if count >= self.after {
            eprintln!("[colorpipe-recover] crash point reached; exiting with code 13");
            exit(13);
        }
        Ok(())
    }
    fn list_core_ids(&self, job: colorpipe::receipt::JobId) -> colorpipe::Result<Vec<usize>> {
        self.inner.list_core_ids(job)
    }
    fn commit_bytes(&self, job: colorpipe::receipt::JobId) -> colorpipe::Result<Option<Vec<u8>>> {
        self.inner.commit_bytes(job)
    }
    fn put_commit_bytes(
        &self,
        job: colorpipe::receipt::JobId,
        bytes: Vec<u8>,
    ) -> colorpipe::Result<()> {
        self.inner.put_commit_bytes(job, bytes)
    }
}

fn print_report(stage: &str, recovered: &colorpipe::RecoveredRender) {
    let report = &recovered.report;
    println!(
        "COLORPIPE_RECOVER {stage} job={} tiles={} reused={} computed={} rejected={} committed={} pixel_crc32={:08x} config_crc32={:08x}",
        recovered.binding.job_id(),
        report.total_tiles,
        report.reused_count(),
        report.rendered_count(),
        report.rejected_count(),
        report.committed_tile_ids.len(),
        recovered.receipt.pixel_crc32,
        recovered.receipt.config_crc32,
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let argv: Vec<String> = env::args().skip(1).collect();
    let command = argv.first().cloned().unwrap_or_else(|| "help".to_string());
    let rest: Vec<String> = argv.into_iter().skip(1).collect();

    if command == "help" || command == "-h" || command == "--help" {
        println!("usage: colorpipe-recover <once|run|resume> [args] (see source docs)");
        return Ok(());
    }

    let args = parse_args(&rest).map_err(|e| format!("argument error: {e}"))?;
    let image = synthetic_image();
    let config = make_config(&args);
    let engine = ColorEngine::new(config)?;
    let working = engine.convert_source_to_working(&image)?;
    let kernel = Arc::new(BoxBlur { radius: 2 }) as Arc<dyn colorpipe::tile::PixelKernel>;

    match command.as_str() {
        "once" => {
            let out = args.positionals.first().ok_or("once requires <out.pam>")?;
            let (rendered, receipt) =
                engine.render_kernel(&working, kernel, FailureSchedule::default())?;
            let pam = render_to_pam(&engine, &rendered)?;
            std::fs::write(out, pam)?;
            println!(
                "COLORPIPE_RECOVER once tiles={} committed={} pixel_crc32={:08x}",
                receipt.tile_count,
                receipt.committed_tiles.len(),
                receipt.pixel_crc32
            );
        }
        "run" => {
            let store_dir = args
                .positionals
                .first()
                .ok_or("run requires <store-dir> <out.pam>")?;
            let out = args
                .positionals
                .get(1)
                .ok_or("run requires <store-dir> <out.pam>")?;
            let store = ReceiptStore::new(store_dir)?;
            match args.crash_after {
                Some(after) if after > 0 => {
                    let crashing = CrashStore {
                        inner: store,
                        after,
                        puts: AtomicU64::new(0),
                    };
                    let recovered = engine.render_kernel_recoverable(
                        &working,
                        kernel,
                        FailureSchedule::default(),
                        &crashing,
                    )?;
                    // The crash decorator exits before this point when armed.
                    let pam = render_to_pam(&engine, &recovered.image)?;
                    std::fs::write(out, pam)?;
                    print_report("run", &recovered);
                }
                _ => {
                    let recovered = engine.render_kernel_recoverable(
                        &working,
                        kernel,
                        FailureSchedule::default(),
                        &store,
                    )?;
                    let pam = render_to_pam(&engine, &recovered.image)?;
                    std::fs::write(out, pam)?;
                    print_report("run", &recovered);
                }
            }
        }
        "resume" => {
            let store_dir = args
                .positionals
                .first()
                .ok_or("resume requires <store-dir> <out.pam>")?;
            let out = args
                .positionals
                .get(1)
                .ok_or("resume requires <store-dir> <out.pam>")?;
            let store = ReceiptStore::new(store_dir)?;
            let recovered = engine.render_kernel_recoverable(
                &working,
                kernel,
                FailureSchedule::default(),
                &store,
            )?;
            let pam = render_to_pam(&engine, &recovered.image)?;
            std::fs::write(out, pam)?;
            print_report("resume", &recovered);
        }
        other => {
            return Err(format!("unknown subcommand {other:?}; expected once|run|resume").into())
        }
    }
    Ok(())
}
