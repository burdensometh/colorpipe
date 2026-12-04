//! End-to-end tests for recoverable tile receipts through the public API.
//!
//! These tests model a process restart by dropping in-memory state and
//! opening a fresh `ReceiptStore` handle (and a fresh `ColorEngine`) against
//! the same on-disk receipt directory.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use colorpipe::pixel::{Image, Rgba};
use colorpipe::receipt::{JobBinding, ReceiptStore};
use colorpipe::reference::{blur_whole_frame, max_abs_error};
use colorpipe::tile::{BorderMode, BoxBlur, FailureSchedule, IdentityKernel, TilePlan};
use colorpipe::ColorEngine;
use colorpipe::ReceiptBackend;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "colorpipe-cp15-{label}-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&path).unwrap();
    path
}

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

fn core_files(root: &PathBuf) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let jobs = root.join("jobs");
    if let Ok(entries) = fs::read_dir(&jobs) {
        for job in entries.flatten() {
            let tiles = job.path().join("tiles");
            if let Ok(cores) = fs::read_dir(&tiles) {
                for core in cores.flatten() {
                    let name = core.file_name().to_string_lossy().into_owned();
                    if name.ends_with(".core") {
                        files.push(core.path());
                    }
                }
            }
        }
    }
    files.sort();
    files
}

#[test]
fn engine_resume_after_failure_is_pixel_identical_to_full_render() {
    let image = pattern(19, 13);
    let cases: Vec<(
        RenderConfigLite,
        Arc<dyn colorpipe::tile::PixelKernel>,
        Option<usize>,
    )> = vec![
        (
            RenderConfigLite {
                tile_w: 7,
                tile_h: 5,
                halo: 2,
                workers: 3,
                border: BorderMode::Clamp,
            },
            Arc::new(BoxBlur { radius: 2 }),
            Some(2),
        ),
        (
            RenderConfigLite {
                tile_w: 5,
                tile_h: 4,
                halo: 1,
                workers: 2,
                border: BorderMode::Mirror,
            },
            Arc::new(BoxBlur { radius: 1 }),
            Some(4),
        ),
        (
            RenderConfigLite {
                tile_w: 4,
                tile_h: 4,
                halo: 0,
                workers: 4,
                border: BorderMode::Clamp,
            },
            Arc::new(IdentityKernel),
            Some(1),
        ),
        (
            RenderConfigLite {
                tile_w: 6,
                tile_h: 3,
                halo: 2,
                workers: 1,
                border: BorderMode::Transparent,
            },
            Arc::new(BoxBlur { radius: 2 }),
            Some(7),
        ),
    ];

    for (lite, kernel, fail_id) in cases {
        let config = colorpipe::config::RenderConfig {
            tile_width: lite.tile_w,
            tile_height: lite.tile_h,
            halo: lite.halo,
            workers: lite.workers,
            border: lite.border,
            ..Default::default()
        };
        let plan = TilePlan::new(19, 13, lite.tile_w, lite.tile_h, lite.halo).unwrap();
        let tile_count = plan.tiles.len();
        let fail_id = fail_id.unwrap() % tile_count;

        let engine = ColorEngine::new(config.clone()).unwrap();
        let (full_image, full_receipt) = engine
            .render_kernel(&image, Arc::clone(&kernel), FailureSchedule::default())
            .unwrap();

        // Independent scalar oracle for the blur cases.
        let radius = kernel.radius();
        if radius > 0 {
            let oracle = blur_whole_frame(&image, radius, lite.border).unwrap();
            assert!(max_abs_error(&full_image, &oracle).unwrap() < 1e-6);
        }

        let dir = temp_dir(&format!(
            "resume-{}-{}-{}",
            lite.tile_w, lite.tile_h, lite.halo
        ));
        let store = ReceiptStore::new(&dir).unwrap();

        // Phase 1: one injected tile failure leaves every other core durable.
        let first = engine.render_kernel_recoverable(
            &image,
            Arc::clone(&kernel),
            FailureSchedule {
                fail_before_tiles: vec![fail_id],
            },
            &store,
        );
        assert!(
            matches!(first, Err(colorpipe::ColorPipeError::InjectedFailure { tile_id }) if tile_id == fail_id),
            "phase 1 should fail at tile {fail_id}, got {first:?}"
        );
        let persisted = core_files(&dir);
        assert_eq!(persisted.len(), tile_count - 1, "case {:?}", lite);

        // Phase 2: a brand-new store handle + engine (process restart).
        let store2 = ReceiptStore::new(&dir).unwrap();
        let engine2 = ColorEngine::new(config).unwrap();
        let recovered = engine2
            .render_kernel_recoverable(
                &image,
                Arc::clone(&kernel),
                FailureSchedule::default(),
                &store2,
            )
            .unwrap();

        assert_eq!(
            recovered.image, full_image,
            "pixels differ for case {lite:?}"
        );
        assert_eq!(
            recovered.receipt, full_receipt,
            "receipt differs for case {lite:?}"
        );
        assert_eq!(
            recovered.receipt.committed_tiles,
            (0..tile_count).collect::<Vec<_>>()
        );
        assert_eq!(
            recovered.report.committed_tile_ids,
            recovered.receipt.committed_tiles
        );
        assert_eq!(recovered.report.reused_count(), tile_count - 1);
        assert_eq!(recovered.report.rendered_count(), 1);
        assert!(recovered.report.rendered_core_ids.contains(&fail_id));
        assert!(recovered.report.rejected_core_ids.is_empty());

        // A third run reuses every verified core.
        let again = engine2
            .render_kernel_recoverable(&image, kernel, FailureSchedule::default(), &store2)
            .unwrap();
        assert_eq!(again.image, full_image);
        assert!(again.report.all_cores_reused());

        let _ = fs::remove_dir_all(&dir);
    }
}

#[derive(Debug, Clone, Copy)]
struct RenderConfigLite {
    tile_w: usize,
    tile_h: usize,
    halo: usize,
    workers: usize,
    border: BorderMode,
}

#[test]
fn tampered_core_is_rejected_and_rebuilt_with_identical_output() {
    let image = pattern(10, 10);
    let config = colorpipe::config::RenderConfig {
        tile_width: 4,
        tile_height: 4,
        halo: 0,
        workers: 2,
        ..Default::default()
    };
    let kernel = Arc::new(IdentityKernel) as Arc<dyn colorpipe::tile::PixelKernel>;
    let engine = ColorEngine::new(config).unwrap();
    let (full, receipt) = engine
        .render_kernel(&image, Arc::clone(&kernel), FailureSchedule::default())
        .unwrap();

    let dir = temp_dir("tamper");
    let store = ReceiptStore::new(&dir).unwrap();
    let _ = engine.render_kernel_recoverable(
        &image,
        Arc::clone(&kernel),
        FailureSchedule {
            fail_before_tiles: vec![2],
        },
        &store,
    );

    let files = core_files(&dir);
    assert_eq!(files.len(), 8); // 9 tiles, tile 2 failed
    let victim_path = files[0].clone();
    let victim_id: usize = victim_path
        .file_stem()
        .unwrap()
        .to_string_lossy()
        .parse::<u64>()
        .unwrap() as usize;
    let mut bytes = fs::read(&victim_path).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x5a;
    fs::write(&victim_path, bytes).unwrap();

    let store2 = ReceiptStore::new(&dir).unwrap();
    let recovered = engine
        .render_kernel_recoverable(&image, kernel, FailureSchedule::default(), &store2)
        .unwrap();
    assert_eq!(recovered.image, full);
    assert_eq!(recovered.receipt, receipt);
    assert!(recovered.report.rejected_core_ids.contains(&victim_id));
    assert!(recovered.report.rendered_core_ids.contains(&victim_id));
}

#[test]
fn tile_size_and_halo_change_invalidates_old_generation_but_it_still_resumes() {
    let image = pattern(13, 11);
    let dir = temp_dir("invalidate");
    let store = ReceiptStore::new(&dir).unwrap();

    let cfg_a = colorpipe::config::RenderConfig {
        tile_width: 5,
        tile_height: 4,
        halo: 1,
        workers: 2,
        border: BorderMode::Clamp,
        ..Default::default()
    };
    let plan_a = TilePlan::new(13, 11, 5, 4, 1).unwrap();
    let kernel_a = Arc::new(BoxBlur { radius: 1 }) as Arc<dyn colorpipe::tile::PixelKernel>;
    let binding_a = JobBinding::new(&cfg_a, &image, &plan_a, kernel_a.as_ref()).unwrap();
    let engine_a = ColorEngine::new(cfg_a.clone()).unwrap();
    let full_a = engine_a
        .render_kernel(&image, Arc::clone(&kernel_a), FailureSchedule::default())
        .unwrap();
    let first_a = engine_a.render_kernel_recoverable(
        &image,
        Arc::clone(&kernel_a),
        FailureSchedule {
            fail_before_tiles: vec![1],
        },
        &store,
    );
    assert!(first_a.is_err());

    // New tile size AND halo -> must be a distinct generation.
    let cfg_b = colorpipe::config::RenderConfig {
        tile_width: 7,
        tile_height: 3,
        halo: 2,
        workers: 3,
        border: BorderMode::Mirror,
        ..Default::default()
    };
    let plan_b = TilePlan::new(13, 11, 7, 3, 2).unwrap();
    let kernel_b = Arc::new(BoxBlur { radius: 2 }) as Arc<dyn colorpipe::tile::PixelKernel>;
    let binding_b = JobBinding::new(&cfg_b, &image, &plan_b, kernel_b.as_ref()).unwrap();
    assert_ne!(binding_a.job_id(), binding_b.job_id());

    let engine_b = ColorEngine::new(cfg_b).unwrap();
    let full_b = engine_b
        .render_kernel(&image, Arc::clone(&kernel_b), FailureSchedule::default())
        .unwrap();
    let run_b = engine_b
        .render_kernel_recoverable(&image, kernel_b, FailureSchedule::default(), &store)
        .unwrap();
    assert_eq!(run_b.image, full_b.0);
    assert_eq!(run_b.receipt, full_b.1);
    assert!(run_b.report.reused_core_ids.is_empty());
    assert_eq!(store.list_job_ids().unwrap().len(), 2);

    // The old generation is still intact and resumable with its own config.
    let store2 = ReceiptStore::new(&dir).unwrap();
    let resume_a = engine_a
        .render_kernel_recoverable(&image, kernel_a, FailureSchedule::default(), &store2)
        .unwrap();
    assert_eq!(resume_a.image, full_a.0);
    assert_eq!(resume_a.receipt, full_a.1);
    assert_eq!(resume_a.report.reused_count(), plan_a.tiles.len() - 1);
    assert_eq!(resume_a.report.rendered_core_ids, vec![1]);
}

#[test]
fn failed_tile_rerun_writes_only_its_own_generation_and_tile() {
    let image = pattern(12, 12);
    let dir = temp_dir("generations");
    let store = ReceiptStore::new(&dir).unwrap();

    let cfg_a = colorpipe::config::RenderConfig {
        tile_width: 4,
        tile_height: 4,
        halo: 0,
        workers: 2,
        ..Default::default()
    };
    let plan_a = TilePlan::new(12, 12, 4, 4, 0).unwrap();
    let kernel_a = Arc::new(IdentityKernel) as Arc<dyn colorpipe::tile::PixelKernel>;
    let binding_a = JobBinding::new(&cfg_a, &image, &plan_a, kernel_a.as_ref()).unwrap();
    let job_a = binding_a.job_id();
    let engine_a = ColorEngine::new(cfg_a).unwrap();
    let full_a = engine_a
        .render_kernel(&image, Arc::clone(&kernel_a), FailureSchedule::default())
        .unwrap();

    // Generation A: fail tile 3 mid-run.
    let _ = engine_a.render_kernel_recoverable(
        &image,
        Arc::clone(&kernel_a),
        FailureSchedule {
            fail_before_tiles: vec![3],
        },
        &store,
    );
    let snapshot_a: Vec<(PathBuf, Vec<u8>)> = fs::read_dir(store.job_dir(job_a))
        .unwrap()
        .flatten()
        .flat_map(|entry| {
            let path = entry.path();
            if path.is_file() {
                vec![(path.clone(), fs::read(&path).unwrap())]
            } else if path.is_dir() {
                fs::read_dir(&path)
                    .unwrap()
                    .flatten()
                    .map(|e| (e.path(), fs::read(e.path()).unwrap()))
                    .collect::<Vec<_>>()
            } else {
                vec![]
            }
        })
        .collect();
    assert!(snapshot_a.iter().any(|(p, _)| p
        .file_name()
        .unwrap()
        .to_string_lossy()
        .contains("00000002")));
    assert!(!snapshot_a.iter().any(|(p, _)| p
        .file_name()
        .unwrap()
        .to_string_lossy()
        .contains("00000003.core")));

    // Generation B: a different plan, completed fully.
    let cfg_b = colorpipe::config::RenderConfig {
        tile_width: 6,
        tile_height: 6,
        halo: 0,
        workers: 2,
        ..Default::default()
    };
    let plan_b = TilePlan::new(12, 12, 6, 6, 0).unwrap();
    let kernel_b = Arc::new(IdentityKernel) as Arc<dyn colorpipe::tile::PixelKernel>;
    let binding_b = JobBinding::new(&cfg_b, &image, &plan_b, kernel_b.as_ref()).unwrap();
    let job_b = binding_b.job_id();
    assert_ne!(job_a, job_b);
    let engine_b = ColorEngine::new(cfg_b).unwrap();
    let full_b = engine_b
        .render_kernel(&image, Arc::clone(&kernel_b), FailureSchedule::default())
        .unwrap();
    let run_b = engine_b
        .render_kernel_recoverable(&image, kernel_b, FailureSchedule::default(), &store)
        .unwrap();
    assert_eq!(run_b.image, full_b.0);
    let snapshot_b: Vec<(PathBuf, Vec<u8>)> = core_files(&dir)
        .into_iter()
        .filter(|p| p.starts_with(store.job_dir(job_b)))
        .map(|p| {
            let bytes = fs::read(&p).unwrap();
            (p, bytes)
        })
        .collect();

    // Rerun A's failed tile (the resume).
    let resume_a = engine_a
        .render_kernel_recoverable(&image, kernel_a, FailureSchedule::default(), &store)
        .unwrap();
    assert_eq!(resume_a.image, full_a.0);
    assert_eq!(resume_a.report.rendered_core_ids, vec![3]);

    // Every previously persisted A file is byte-unchanged; only tile 3's
    // core and the commit marker were added inside A's directory.
    for (path, bytes) in &snapshot_a {
        assert_eq!(
            fs::read(path).unwrap(),
            *bytes,
            "A file mutated by rerun: {path:?}"
        );
    }
    assert!(store.core_bytes(job_a, 3).unwrap().is_some());
    assert!(store.read_commit(job_a).unwrap().is_some());

    // Generation B's files were not touched by A's rerun.
    for (path, bytes) in &snapshot_b {
        assert_eq!(
            fs::read(path).unwrap(),
            *bytes,
            "B file overwritten by A rerun: {path:?}"
        );
    }

    // Nothing exists outside the content-addressed jobs namespace.
    let root_entries: Vec<String> = fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(root_entries, vec!["jobs".to_string()]);

    let _ = plan_b;
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn receipt_dir_convenience_entrypoint_resumes() {
    let image = pattern(9, 9);
    let config = colorpipe::config::RenderConfig {
        tile_width: 3,
        tile_height: 3,
        halo: 0,
        workers: 1,
        ..Default::default()
    };
    let kernel = Arc::new(IdentityKernel) as Arc<dyn colorpipe::tile::PixelKernel>;
    let engine = ColorEngine::new(config).unwrap();
    let (full, receipt) = engine
        .render_kernel(&image, Arc::clone(&kernel), FailureSchedule::default())
        .unwrap();

    let dir = temp_dir("dir-entry");
    // Phase 1 fails tile 4 of the 3x3 grid; the other eight cores persist.
    let first = engine.render_kernel_with_receipt_dir(
        &image,
        Arc::clone(&kernel),
        FailureSchedule {
            fail_before_tiles: vec![4],
        },
        &dir,
    );
    assert!(matches!(
        first,
        Err(colorpipe::ColorPipeError::InjectedFailure { tile_id: 4 })
    ));

    // Phase 2 uses the path-based convenience entry point (fresh store handle
    // inside the method) and resumes from the durable directory.
    let resumed = engine
        .render_kernel_with_receipt_dir(&image, kernel, FailureSchedule::default(), &dir)
        .unwrap();
    assert_eq!(resumed.image, full);
    assert_eq!(resumed.receipt, receipt);
    assert_eq!(resumed.report.total_tiles, 9);
    assert_eq!(resumed.report.reused_count(), 8);
    assert_eq!(resumed.report.rendered_core_ids, vec![4]);
    assert_eq!(
        resumed.report.committed_tile_ids,
        (0..9).collect::<Vec<_>>()
    );

    let _ = fs::remove_dir_all(&dir);
}
