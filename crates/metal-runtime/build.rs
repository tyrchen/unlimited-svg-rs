//! AOT-compiles all native Metal 4 (`.metal`) compute shaders into a single embedded
//! `unlimited_svg_metal4.metallib` at build time (`clade:DES-401`).
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used
)]

use std::{
    env,
    ffi::OsStr,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let shaders_dir = manifest_dir.join("shaders");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap_or_default());

    println!("cargo:rerun-if-changed={}", shaders_dir.display());

    let mut shader_files: Vec<PathBuf> = fs::read_dir(&shaders_dir)
        .expect("failed to read crates/metal-runtime/shaders directory")
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| p.extension() == Some(OsStr::new("metal")))
        .collect();
    shader_files.sort();

    assert!(
        !shader_files.is_empty(),
        "no .metal shader files found in {}",
        shaders_dir.display()
    );

    let metal4_supported = Command::new("xcrun")
        .args(["metal", "-std=metal4.0", "-x", "metal", "-E", "-"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success());

    let std_flag = if metal4_supported {
        "-std=metal4.0"
    } else {
        "-std=metal3.2"
    };

    let mut air_files = Vec::with_capacity(shader_files.len());
    for shader in &shader_files {
        println!("cargo:rerun-if-changed={}", shader.display());
        let stem = shader
            .file_stem()
            .and_then(OsStr::to_str)
            .expect("invalid shader filename");
        let air_path = out_dir.join(format!("{stem}.air"));
        compile_metal_to_air(shader, &shaders_dir, &air_path, std_flag);
        air_files.push(air_path);
    }

    let metallib_path = out_dir.join("unlimited_svg_metal4.metallib");
    let status = Command::new("xcrun")
        .arg("metallib")
        .args(&air_files)
        .arg("-o")
        .arg(&metallib_path)
        .status()
        .expect("failed to invoke xcrun metallib");
    assert!(
        status.success(),
        "xcrun metallib failed while linking {}",
        metallib_path.display()
    );
}

fn compile_metal_to_air(shader: &Path, include_dir: &Path, air_path: &Path, std_flag: &str) {
    let status = Command::new("xcrun")
        .args([
            "metal",
            std_flag,
            "-O2",
            "-ffast-math",
            "-I",
            include_dir.to_str().unwrap_or("."),
            "-c",
        ])
        .arg(shader)
        .arg("-o")
        .arg(air_path)
        .status()
        .expect("failed to invoke xcrun metal");
    assert!(
        status.success(),
        "xcrun metal ({std_flag}) failed for {}",
        shader.display()
    );
}
