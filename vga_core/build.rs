fn main() {
    // cfg(cuda) = `gpu` feature on a target that has CUDA. On macOS the
    // feature is accepted but compiles nothing; cuda requests raise at runtime.
    println!("cargo::rustc-check-cfg=cfg(cuda)");
    let gpu = std::env::var_os("CARGO_FEATURE_GPU").is_some();
    let macos = std::env::var("CARGO_CFG_TARGET_OS").unwrap() == "macos";
    if !gpu || macos {
        return;
    }
    println!("cargo:rustc-cfg=cuda");

    let out_dir = std::env::var("OUT_DIR").unwrap();

    let kernels = [
        ("src/kernels/hll.cu", "hll.ptx"),
    ];

    for (src, ptx) in &kernels {
        let status = std::process::Command::new("nvcc")
            .args([
                "-ptx",
                "-O3",
                "--use_fast_math",
                "-arch=sm_86",
                src,
                "-o",
                &format!("{}/{}", out_dir, ptx),
            ])
            .status()
            .expect("nvcc not found — install CUDA toolkit");
        assert!(status.success(), "nvcc failed to compile {}", src);
        println!("cargo:rerun-if-changed={}", src);
    }
}
