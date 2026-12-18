#[path = "build_support/mod.rs"]
mod native;
use std::{env, path::PathBuf, process::Command};
fn main() {
    assert_eq!(
        env::var("HOST").unwrap(),
        env::var("TARGET").unwrap(),
        "Lean core cross-compilation is not supported by this build recipe"
    );
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let lean = manifest.join("lean");
    for path in [
        "lean/CatenaLean",
        "lean/CatenaLean.lean",
        "lean/lakefile.toml",
        "lean/lean-toolchain",
        "lean/trusted-environment.json",
        "native",
        "src",
        "build_support",
        "build.rs",
        "Cargo.toml",
    ] {
        println!("cargo:rerun-if-changed={path}");
    }
    println!("cargo:rerun-if-env-changed=CATENA_LEAN_TOOLCHAIN");
    let tc = env::var_os("CATENA_LEAN_TOOLCHAIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let o = Command::new("lean")
                .arg("--print-prefix")
                .current_dir(&lean)
                .output()
                .expect("Lean toolchain required");
            assert!(o.status.success());
            PathBuf::from(String::from_utf8(o.stdout).unwrap().trim())
        })
        .canonicalize()
        .expect("Lean toolchain directory must exist");
    println!(
        "cargo:rustc-env=CATENA_LEAN_VERSION={}",
        native::lean_version()
    );
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    native::build(&tc, &manifest, &out, &mut |mut c| {
        let o = c.output()?;
        if !o.status.success() {
            return Err(format!(
                "{c:?}\n{}\n{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            )
            .into());
        }
        Ok(o.stdout)
    })
    .expect("build bundled Lean core");
    for p in [&out, &tc.join("lib/lean"), &tc.join("lib")] {
        println!("cargo:rustc-link-search=native={}", p.display());
    }
    for lib in ["catena_shim", "catena__lean_CatenaLean"]
        .into_iter()
        .chain(native::LIBRARIES.iter().copied())
    {
        println!("cargo:rustc-link-lib=static={lib}");
    }
    for lib in ["m", "dl", "pthread"] {
        println!("cargo:rustc-link-lib={lib}");
    }
}
