//! Process-boundary tests for the `colorpipe-recover` driver.
//!
//! These spawn the actual compiled binary: a crashing run exits with code 13
//! after persisting a fixed number of cores; a fresh `resume` process then
//! reuses them and must emit a PAM byte-identical to a one-shot `once` run.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "colorpipe-cp15-cli-{label}-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&path).unwrap();
    path
}

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_colorpipe-recover")
}

fn run(args: &[&str]) -> std::process::Output {
    Command::new(binary())
        .args(args)
        .output()
        .expect("failed to spawn colorpipe-recover")
}

fn count_core_files(store: &PathBuf) -> usize {
    let mut count = 0;
    let jobs = store.join("jobs");
    for job in fs::read_dir(&jobs).unwrap().flatten() {
        let tiles = job.path().join("tiles");
        if let Ok(entries) = fs::read_dir(&tiles) {
            count += entries
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().ends_with(".core"))
                .count();
        }
    }
    count
}

fn count_job_dirs(store: &PathBuf) -> usize {
    fs::read_dir(store.join("jobs"))
        .unwrap()
        .flatten()
        .filter(|e| e.path().is_dir())
        .count()
}

#[test]
fn crash_after_four_cores_then_resume_matches_one_shot_pam() {
    let dir = temp_dir("crash-resume");
    let full = dir.join("full.pam");
    let store = dir.join("store");
    let crash_out = dir.join("crash.pam");
    let resumed = dir.join("resumed.pam");

    let once = run(&["once", full.to_str().unwrap(), "--workers", "1"]);
    assert!(
        once.status.success(),
        "once failed: {}",
        String::from_utf8_lossy(&once.stderr)
    );

    // workers=1 makes core persistence strictly sequential, so exactly four
    // core files exist when the crash decorator exits.
    let crash = run(&[
        "run",
        store.to_str().unwrap(),
        crash_out.to_str().unwrap(),
        "--workers",
        "1",
        "--crash-after",
        "4",
    ]);
    assert_eq!(
        crash.status.code(),
        Some(13),
        "crash run should exit 13; stdout={} stderr={}",
        String::from_utf8_lossy(&crash.stdout),
        String::from_utf8_lossy(&crash.stderr)
    );
    assert!(
        !crash_out.exists(),
        "crash run must not publish an output PAM"
    );
    assert_eq!(count_core_files(&store), 4);

    // A brand-new process resumes the same generation with identical config.
    let resume = run(&[
        "resume",
        store.to_str().unwrap(),
        resumed.to_str().unwrap(),
        "--workers",
        "1",
    ]);
    assert!(
        resume.status.success(),
        "resume failed: {}",
        String::from_utf8_lossy(&resume.stderr)
    );
    let stdout = String::from_utf8_lossy(&resume.stdout);
    assert!(
        stdout.contains("reused=4 computed=12 rejected=0"),
        "unexpected resume report: {stdout}"
    );

    let full_bytes = fs::read(&full).unwrap();
    let resumed_bytes = fs::read(&resumed).unwrap();
    assert_eq!(
        resumed_bytes, full_bytes,
        "resumed PAM must equal one-shot PAM bytes"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn completed_run_then_resume_reuses_every_core() {
    let dir = temp_dir("all-cached");
    let full = dir.join("full.pam");
    let store = dir.join("store");
    let first = dir.join("first.pam");
    let cached = dir.join("cached.pam");

    let once = run(&["once", full.to_str().unwrap(), "--workers", "2"]);
    assert!(
        once.status.success(),
        "{}",
        String::from_utf8_lossy(&once.stderr)
    );

    let run_out = run(&[
        "run",
        store.to_str().unwrap(),
        first.to_str().unwrap(),
        "--workers",
        "2",
    ]);
    assert!(
        run_out.status.success(),
        "{}",
        String::from_utf8_lossy(&run_out.stderr)
    );

    let resume = run(&[
        "resume",
        store.to_str().unwrap(),
        cached.to_str().unwrap(),
        "--workers",
        "2",
    ]);
    assert!(
        resume.status.success(),
        "{}",
        String::from_utf8_lossy(&resume.stderr)
    );
    let stdout = String::from_utf8_lossy(&resume.stdout);
    assert!(stdout.contains("reused=16 computed=0"), "report: {stdout}");

    let full_bytes = fs::read(&full).unwrap();
    assert_eq!(fs::read(&first).unwrap(), full_bytes);
    assert_eq!(fs::read(&cached).unwrap(), full_bytes);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn changed_tile_size_creates_new_generation_and_old_one_still_resumes() {
    let dir = temp_dir("tile-change");
    let store = dir.join("store");
    let crash_out = dir.join("crash.pam");
    let old_full = dir.join("old-full.pam");
    let old_resumed = dir.join("old-resumed.pam");
    let new_full = dir.join("new-full.pam");
    let new_resumed = dir.join("new-resumed.pam");

    // Crash the default 24x20 / halo-2 generation after 3 cores.
    let crash = run(&[
        "run",
        store.to_str().unwrap(),
        crash_out.to_str().unwrap(),
        "--workers",
        "1",
        "--crash-after",
        "3",
    ]);
    assert_eq!(crash.status.code(), Some(13));

    // Change tile size (and keep halo legal for radius 2).  This must land in
    // a fresh generation and produce output equal to a one-shot new config.
    let new_once = run(&[
        "once",
        new_full.to_str().unwrap(),
        "--tile",
        "12x10",
        "--halo",
        "2",
        "--workers",
        "1",
    ]);
    assert!(
        new_once.status.success(),
        "{}",
        String::from_utf8_lossy(&new_once.stderr)
    );
    let new_resume = run(&[
        "resume",
        store.to_str().unwrap(),
        new_resumed.to_str().unwrap(),
        "--tile",
        "12x10",
        "--halo",
        "2",
        "--workers",
        "1",
    ]);
    assert!(
        new_resume.status.success(),
        "{}",
        String::from_utf8_lossy(&new_resume.stderr)
    );
    let new_stdout = String::from_utf8_lossy(&new_resume.stdout);
    assert!(
        new_stdout.contains("tiles=56 reused=0 computed=56"),
        "report: {new_stdout}"
    );
    assert_eq!(
        fs::read(&new_resumed).unwrap(),
        fs::read(&new_full).unwrap()
    );

    // Two generations now coexist.
    assert_eq!(count_job_dirs(&store), 2);

    // The old generation resumes with its original config, reusing 3 cores.
    let old_once = run(&["once", old_full.to_str().unwrap(), "--workers", "1"]);
    assert!(
        old_once.status.success(),
        "{}",
        String::from_utf8_lossy(&old_once.stderr)
    );
    let old_resume = run(&[
        "resume",
        store.to_str().unwrap(),
        old_resumed.to_str().unwrap(),
        "--workers",
        "1",
    ]);
    assert!(
        old_resume.status.success(),
        "{}",
        String::from_utf8_lossy(&old_resume.stderr)
    );
    let old_stdout = String::from_utf8_lossy(&old_resume.stdout);
    assert!(
        old_stdout.contains("tiles=16 reused=3 computed=13"),
        "report: {old_stdout}"
    );
    assert_eq!(
        fs::read(&old_resumed).unwrap(),
        fs::read(&old_full).unwrap()
    );
    assert_eq!(count_job_dirs(&store), 2);

    let _ = fs::remove_dir_all(&dir);
}
