//! Reproducible large-image check for the bounded row encoder.
//!
//! Run one phase per process so that the Linux high-water mark captured by
//! `peak_rss_kb` belongs to that phase alone:
//!
//! ```text
//! cargo run --release --example large_stream_check -- memory /tmp/cp-large
//! cargo run --release --example large_stream_check -- stream /tmp/cp-large
//! cargo run --release --example large_stream_check -- cap    /tmp/cp-large
//! ```
//!
//! `memory` and `stream` write the same four files; a separate decoder can
//! compare them byte for byte.  Each prints the peak resident set in KB.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use colorpipe::codec::{encode_portable, encode_portable_to_file_atomic, PortableFormat, DEFAULT_MAX_ROW_BYTES};
use colorpipe::config::Precision;
use colorpipe::pixel::{Image, Rgba};

const WIDTH: usize = 3000;
const HEIGHT: usize = 2000;

fn gradient(width: usize, height: usize) -> Image {
    let mut pixels = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            pixels.push(Rgba::new(
                x as f32 / (width - 1) as f32,
                y as f32 / (height - 1) as f32,
                ((x * 7 + y * 13) % 251) as f32 / 250.0,
                ((x + y * 3) % 97) as f32 / 96.0,
            ));
        }
    }
    Image::from_pixels(width, height, pixels).expect("gradient is valid")
}

fn peak_rss_kb() -> usize {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .and_then(|rest| rest.trim().split_whitespace().next())
        .and_then(|kb| kb.parse().ok())
        .unwrap_or(0)
}

fn targets(dir: &Path) -> [(PathBuf, PortableFormat, Precision); 4] {
    [
        (dir.join("large.ppm.u8"), PortableFormat::Ppm, Precision::U8),
        (dir.join("large.ppm.u16"), PortableFormat::Ppm, Precision::U16),
        (dir.join("large.pam.u8"), PortableFormat::Pam, Precision::U8),
        (dir.join("large.pam.u16"), PortableFormat::Pam, Precision::U16),
    ]
}

fn run(phase: &str, dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(dir)?;
    if phase == "cap" {
        // A 350 000-pixel-wide one-bit image needs a 1.4 MB U8 PAM row;
        // the caller's 1 MB cap must reject it before writing anything.
        let wide = Image::new(350_000, 2, Rgba::new(0.2, 0.4, 0.6, 0.8))?;
        let row = 350_000 * 4;
        let error = encode_portable_to_file_atomic(
            &dir.join("too-wide.pam"),
            &wide,
            PortableFormat::Pam,
            Precision::U8,
            DEFAULT_MAX_ROW_BYTES,
        )
        .expect_err("row cap must reject");
        println!("cap phase: rejected row of {row} bytes with {error}");
        return Ok(());
    }

    let image = gradient(WIDTH, HEIGHT);
    let baseline = peak_rss_kb();
    for (path, format, precision) in targets(dir) {
        let path = if phase == "stream" {
            path.with_file_name(format!("{}.stream", path.file_name().unwrap().to_string_lossy()))
        } else {
            path
        };
        match phase {
            "memory" => {
                let bytes = encode_portable(&image, format, precision)?;
                std::fs::write(&path, &bytes)?;
            }
            "stream" => {
                encode_portable_to_file_atomic(&path, &image, format, precision, DEFAULT_MAX_ROW_BYTES)?;
            }
            other => return Err(format!("unknown phase {other}").into()),
        }
        println!("  wrote {} (peak {} KB, image baseline {} KB)", path.display(), peak_rss_kb(), baseline);
    }
    Ok(())
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let phase = args.next().unwrap_or_else(|| "stream".into());
    let dir = PathBuf::from(args.next().unwrap_or_else(|| "/tmp/cp-large".into()));
    match run(&phase, &dir) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{phase} phase failed: {error}");
            ExitCode::FAILURE
        }
    }
}
