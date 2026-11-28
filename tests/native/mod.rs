//! Shared part of the C and Python test drivers: finding the cdylib of this
//! test run.
#![allow(dead_code)]

use std::{
    env::consts,
    path::{Path, PathBuf},
    process::Command,
    sync::OnceLock,
};

/// The features of the crate this test run was built with, all of them, so
/// that the library is built with the same ones.
const FEATURES: [(&str, bool); 7] = [
    ("c", cfg!(feature = "c")),
    ("cpp", cfg!(feature = "cpp")),
    ("js", cfg!(feature = "js")),
    ("multi_threaded", cfg!(feature = "multi_threaded")),
    ("python", cfg!(feature = "python")),
    ("single_threaded", cfg!(feature = "single_threaded")),
    ("wgpu", cfg!(feature = "wgpu")),
];

/// The cdylib built with this test run's features.
///
/// Where cargo keeps the one it built for the test run is not a stable
/// interface: up to Rust 1.99 it was next to the test binary, in
/// `target/<profile>/deps`; since 1.100 (build-dir layout v2) every unit has
/// a directory of its own and nothing in the test run points to the
/// library's. Cargo's JSON messages are stable, so cargo is asked: building
/// the library again with the same features, profile and target directory
/// finds it fresh and reports the cdylib, copied to `target/<profile>`
/// (`cargo test` alone leaves that copy stale). The build inherits the
/// environment, so `RUSTFLAGS` (`./test.sh`) and the instrumentation of
/// cargo-llvm-cov match too. Should anything else differ (another profile, a
/// `--target`), cargo builds the library once more with the same features.
pub fn lib_path() -> &'static Path {
    static LIB: OnceLock<PathBuf> = OnceLock::new();
    LIB.get_or_init(build_lib)
}

/// The directory of [`lib_path`].
pub fn lib_dir() -> PathBuf {
    lib_path()
        .parent()
        .expect("library has a parent directory")
        .to_path_buf()
}

fn build_lib() -> PathBuf {
    let lib_name = format!("{}r3v_voxelizer{}", consts::DLL_PREFIX, consts::DLL_SUFFIX);
    let features: Vec<_> = FEATURES
        .iter()
        .filter(|(_, enabled)| *enabled)
        .map(|(name, _)| *name)
        .collect();
    // `cargo test` builds with the test profile, `--release` with release
    let profile = if cfg!(debug_assertions) {
        "test"
    } else {
        "release"
    };
    // `<target dir>/tmp`. cargo-llvm-cov passes its own target directory on
    // the command line only, the environment does not have it.
    let target_dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .parent()
        .expect("the target tmp directory is inside the target directory");
    let output = Command::new(env!("CARGO"))
        .args(["build", "--lib", "--frozen", "--no-default-features"])
        .args([
            "--message-format=json-render-diagnostics",
            "--profile",
            profile,
        ])
        .arg("--features")
        .arg(features.join(","))
        .arg("--manifest-path")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"))
        .arg("--target-dir")
        .arg(target_dir)
        .output()
        .expect("failed to run cargo");
    assert!(
        output.status.success(),
        "building {lib_name} failed ({}):\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|message| {
            message["reason"] == "compiler-artifact" && message["target"]["name"] == "r3v_voxelizer"
        })
        .flat_map(|message| message["filenames"].as_array().cloned().unwrap_or_default())
        .filter_map(|file| file.as_str().map(PathBuf::from))
        .find(|file| file.file_name() == Some(lib_name.as_ref()))
        .unwrap_or_else(|| panic!("cargo built no {lib_name}; build with a binding feature"))
}
