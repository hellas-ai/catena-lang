//! Owned state streamed through `SafeRuntime` must not pin GPU memory per call.
//!
//! Every call moves a 32 MiB owned state through the child and back, as a
//! streamed step loop does, borrows a long-lived parent buffer, uploads a
//! fresh parent input, and returns an output that grows on every call. ROCm keeps every IPC-exported allocation alive until
//! its process exits, even after `hipFree`, so before the fix this grew both
//! processes' GPU memory by about two states per call.
//!
//! Requires a HIP GPU whose driver reports per-client memory in
//! `/proc/<pid>/fdinfo` (amdgpu): `cargo test -p catena-lang --features
//! runtime-tests --test safe_runtime_ipc_retention`.
use std::{collections::BTreeMap, fs};

use catena_lang::runtime::{
    GeneratedFunction, GpuDialect, MemOwn, RuntimeModule, Value, ValueKind,
};
use catena_lang::safe_runtime::{SafeRuntime, run_safe_runtime_child_if_requested};

const HIP: GpuDialect = GpuDialect::Hip;
const STATE_BYTES: u64 = 32 << 20;
const WARMUP_CALLS: u64 = 4;
const CALLS: u64 = 24;

/// `init(n)` allocates a state; `step` replaces it with a fresh copy that
/// records the step, as generated code allocates every owned output afresh.
fn module() -> RuntimeModule {
    let source = r#"#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>
struct Mem { void* data; uint64_t len; };
static void check(hipError_t e) { if (e != hipSuccess) abort(); }
extern "C" void init(uint64_t n, Mem* out) {
    void* p = nullptr; check(hipMalloc(&p, n)); check(hipMemset(p, 0x5a, n)); *out = {p, n};
}
extern "C" void step(Mem weights, Mem state, Mem input, uint64_t i, Mem* state_out, Mem* token, Mem* grown) {
    void* p = nullptr; check(hipMalloc(&p, state.len));
    check(hipMemcpy(p, state.data, state.len, hipMemcpyDeviceToDevice));
    check(hipMemcpy(p, &i, sizeof i, hipMemcpyHostToDevice));
    check(hipFree(state.data)); check(hipFree(input.data));
    *state_out = {p, state.len};
    void* t = nullptr; check(hipMalloc(&t, weights.len)); *token = {t, weights.len};
    check(hipMemcpy(t, weights.data, weights.len, hipMemcpyDeviceToDevice));
    uint64_t n = (i + 1) * 65536 + 1; void* g = nullptr; check(hipMalloc(&g, n));
    check(hipMemset(g, int(i & 0xff), n)); *grown = {g, n};
}
"#;
    RuntimeModule::new(
        HIP,
        source,
        [
            GeneratedFunction {
                source_name: "init".into(),
                symbol: "init".into(),
                inputs: vec![ValueKind::U64],
                outputs: vec![ValueKind::MemOwn],
            },
            GeneratedFunction {
                source_name: "step".into(),
                symbol: "step".into(),
                inputs: vec![
                    ValueKind::MemRef,
                    ValueKind::MemOwn,
                    ValueKind::MemOwn,
                    ValueKind::U64,
                ],
                outputs: vec![ValueKind::MemOwn; 3],
            },
        ],
    )
}

/// GPU memory (GTT plus VRAM, bytes) that amdgpu charges to `pid`.
fn gpu_bytes(pid: &str) -> u64 {
    let mut clients = BTreeMap::new();
    let Ok(entries) = fs::read_dir(format!("/proc/{pid}/fdinfo")) else {
        return 0;
    };
    for entry in entries.flatten() {
        let Ok(text) = fs::read_to_string(entry.path()) else {
            continue;
        };
        if !text.lines().any(|l| l == "drm-driver:\tamdgpu") {
            continue;
        }
        let field = |name: &str| {
            text.lines()
                .find_map(|l| l.strip_prefix(name))
                .map(|v| v.trim().to_owned())
        };
        let bytes = |name: &str| match field(name)
            .as_deref()
            .and_then(|v| v.split_once(' '))
            .map(|(n, unit)| (n.parse::<u64>().unwrap(), unit))
        {
            Some((n, "KiB")) => n << 10,
            Some((n, "MiB")) => n << 20,
            Some((n, _)) => n,
            None => 0,
        };
        // Duplicated descriptors share one DRM client.
        clients.insert(
            field("drm-client-id:").unwrap_or_default(),
            bytes("drm-total-gtt:") + bytes("drm-total-vram:"),
        );
    }
    clients.values().sum()
}

/// GPU memory of this process and of its SafeRuntime child.
fn gpu_bytes_with_children() -> (u64, u64) {
    let mut children = 0;
    for task in fs::read_dir("/proc/self/task").unwrap().flatten() {
        let pids = fs::read_to_string(task.path().join("children")).unwrap_or_default();
        children += pids.split_whitespace().map(gpu_bytes).sum::<u64>();
    }
    (gpu_bytes("self"), children)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if run_safe_runtime_child_if_requested()? {
        return Ok(());
    }
    let mut safe = SafeRuntime::new(HIP)?;
    let artifact = safe.load(module())?;
    let weights = MemOwn::from_u64_slice(&[7; 512], HIP)?;
    let mut state = artifact
        .exec_values("init", vec![STATE_BYTES.into()])?
        .pop()
        .unwrap();
    let mut baseline = 0;
    for i in 0..CALLS {
        let input = MemOwn::from_u64_slice(&[i; 1024], HIP)?;
        let mut out = artifact.exec_values(
            "step",
            vec![weights.as_ref().into(), state, input.into(), i.into()],
        )?;
        let Value::MemOwn(grown) = out.pop().unwrap() else {
            unreachable!()
        };
        let grown = grown.to_u8_vec();
        assert_eq!(grown.len() as u64, (i + 1) * 65536 + 1);
        assert!(grown.iter().all(|&b| b == i as u8));
        let Value::MemOwn(token) = out.pop().unwrap() else {
            unreachable!()
        };
        assert_eq!(token.to_u64_vec(), [7; 512]);
        state = out.pop().unwrap();
        let (parent, child) = gpu_bytes_with_children();
        let used = parent + child;
        assert!(used > 0, "amdgpu reported no memory for this process");
        println!(
            "call {i}: parent {} MiB, child {} MiB",
            parent >> 20,
            child >> 20
        );
        if i + 1 == WARMUP_CALLS {
            baseline = used;
        }
    }
    let Value::MemOwn(state) = state else {
        unreachable!()
    };
    let bytes = state.to_u8_vec();
    assert_eq!(bytes[..8], (CALLS - 1).to_le_bytes());
    assert!(bytes[8..].iter().all(|&b| b == 0x5a));
    drop(state);
    let (parent, child) = gpu_bytes_with_children();
    let used = parent + child;
    let growth = used.saturating_sub(baseline);
    assert!(
        growth < STATE_BYTES,
        "GPU memory grew {} MiB over {} calls after warm-up",
        growth >> 20,
        CALLS - WARMUP_CALLS
    );
    println!(
        "GPU memory flat over {} calls (growth {} KiB)",
        CALLS - WARMUP_CALLS,
        growth >> 10
    );
    Ok(())
}
