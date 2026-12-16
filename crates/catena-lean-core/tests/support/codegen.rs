use std::{fs, process::Command};

/// Compile generated common C++ with fake runtime calls and a threaded launch
/// simulator. Actual GPU compiler tests are opt-in below.
pub fn run_cpp(source: &str, main: &str) {
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir(dir.path().join("hip")).unwrap();
    for header in ["cuda_runtime.h", "hip/hip_runtime.h"] {
        fs::write(dir.path().join(header), include_str!("gpu_stub.hpp")).unwrap();
    }
    let mut rewritten = source.replace(
        "extern __shared__ unsigned char catena_shared[];",
        "unsigned char* catena_shared=test_shared;",
    );
    while let Some(launch) = rewritten.find("<<<") {
        let start = rewritten[..launch]
            .rfind(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .map_or(0, |i| i + 1);
        let kernel = &rewritten[start..launch];
        let config_end = launch + 3 + rewritten[launch + 3..].find(">>>(").unwrap();
        let end = config_end + 4 + rewritten[config_end + 4..].find(";").unwrap();
        let args = rewritten[config_end + 4..end]
            .trim()
            .strip_suffix(')')
            .unwrap();
        let replacement = format!(
            "test_launch({}, {}{}{})",
            &rewritten[launch + 3..config_end],
            kernel,
            if args.trim().is_empty() { "" } else { ", " },
            args
        );
        rewritten.replace_range(start..end, &replacement);
    }
    let path = dir.path().join("generated.cpp");
    fs::write(&path, format!("{rewritten}\n{ABORT_CHECK}\n{main}")).unwrap();
    let output = Command::new("g++")
        .args([
            "-std=c++17",
            "-O1",
            "-ffp-contract=off",
            "-fno-fast-math",
            "-pthread",
        ])
        .arg("-I")
        .arg(dir.path())
        .arg(&path)
        .arg("-o")
        .arg(dir.path().join("run"))
        .output()
        .expect("g++ is needed for codegen runtime tests");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let output = Command::new(dir.path().join("run")).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

const ABORT_CHECK: &str = r#"
#include <sys/wait.h>
#include <sys/resource.h>
#include <unistd.h>
#include <signal.h>
template<class F> void test_expect_abort(F fn) {
    auto child=fork();
    if(child<0) abort();
    if(child==0) {
        struct rlimit limit{0,0}; setrlimit(RLIMIT_CORE,&limit);
        fn(); _exit(1);
    }
    int status=0;
    if(waitpid(child,&status,0)!=child || !WIFSIGNALED(status) || WTERMSIG(status)!=SIGABRT) abort();
}
"#;
