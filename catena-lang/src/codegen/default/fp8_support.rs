//! E4M3 storage/conversion on CUDA and HIP. Native tensor instructions are separate.
use crate::runtime::GpuDialect;
pub(super) fn render(dialect: GpuDialect, bf16: bool) -> String {
    if dialect == GpuDialect::Hip {
        let mut source = [include_str!("fp8_portable.h"), include_str!("fp8_hip.h")].concat();
        if bf16 {
            source.push_str(
                r#"
__host__ __device__ inline catena_fp8_e4m3_t catena_fp8_e4m3_from_bf16(catena_bf16_t value) {
    return catena_fp8_e4m3_from_f32(catena_bf16_to_f32(value));
}
__host__ __device__ inline catena_bf16_t catena_fp8_e4m3_to_bf16(catena_fp8_e4m3_t value) {
    return catena_u16_bitcast_bf16(uint16_t(catena_fp8_portable::to_f32_bits(value.bits)>>16));
}
"#,
            );
        }
        return source;
    }
    let mut source = String::from(
        r#"#include <cuda_fp8.h>
typedef __nv_fp8_e4m3 catena_fp8_e4m3_t;
struct catena_fp8_e4m3x4_t { uint32_t bits; };
static_assert(sizeof(catena_fp8_e4m3x4_t) == 4, "four packed E4M3 values");
__host__ __device__ inline catena_fp8_e4m3x4_t catena_fp8_pack4(float a, float b, float c, float d) {
    return {__nv_fp8x4_e4m3(make_float4(a,b,c,d)).__x};
}
static_assert(sizeof(catena_fp8_e4m3_t) == 1, "E4M3 must occupy one byte");
static_assert(alignof(catena_fp8_e4m3_t) == 1, "E4M3 must have byte alignment");
// CUDA constructors use round-to-nearest-even and __NV_SATFINITE.
__host__ __device__ static inline catena_fp8_e4m3_t catena_fp8_e4m3_from_f32(float value) {
    return catena_fp8_e4m3_t(value);
}

__host__ __device__ static inline float catena_fp8_e4m3_to_f32(catena_fp8_e4m3_t value) {
    return static_cast<float>(value);
}
"#,
    );
    if bf16 {
        source.push_str(
            r#"__host__ __device__ static inline catena_fp8_e4m3_t catena_fp8_e4m3_from_bf16(catena_bf16_t value) {
    return catena_fp8_e4m3_t(value);
}
__host__ __device__ static inline catena_bf16_t catena_fp8_e4m3_to_bf16(catena_fp8_e4m3_t value) {
    return static_cast<catena_bf16_t>(value);
}
"#,
        );
    }
    source
}

#[cfg(test)]
mod tests {
    use super::super::{lower_types::CType, *};

    fn scalar(name: &str) -> Obj {
        node("val", vec![node(name, vec![])])
    }
    fn value(ty: Obj, name: &str) -> Value {
        Value {
            ty,
            repr: Repr::Runtime(name.into()),
        }
    }

    #[test]
    fn conversions_check_operands_results_and_support_host_and_device() {
        let templates = BTreeMap::new();
        for place in [Place::Host, Place::Device] {
            for (op, input, output) in [
                ("f32.to-fp8.e4m3", "f32", "fp8.e4m3"),
                ("fp8.e4m3.to-f32", "fp8.e4m3", "f32"),
                ("bf16.to-fp8.e4m3", "bf16", "fp8.e4m3"),
                ("fp8.e4m3.to-bf16", "fp8.e4m3", "bf16"),
            ] {
                let mut l = Lowerer::new(&templates);
                l.place = place;
                let args = vec![value(scalar(input), "input")];
                assert!(l.lower_operation(op, vec![], &[scalar(output)]).is_err());
                assert!(
                    l.lower_operation(op, vec![args[0].clone(); 2], &[scalar(output)])
                        .is_err()
                );
                assert!(
                    l.lower_operation(op, vec![value(scalar("u32"), "bad")], &[scalar(output)])
                        .is_err()
                );
                assert!(
                    l.lower_operation(op, args.clone(), &[scalar("u32")])
                        .is_err()
                );
                assert!(l.body.is_empty());
                l.lower_operation(op, args, &[scalar(output)]).unwrap();
                assert!(l.modules.fp8);
                assert_eq!(l.modules.bf16, input == "bf16" || output == "bf16");
            }
        }
        assert_eq!(runtime(&scalar("fp8.e4m3")).unwrap(), Some(CType::Fp8E4m3));
        assert!(!CType::Fp8E4m3.numeric());
        assert!(CType::Fp8E4m3.abi().is_none());
    }

    fn memory_module() -> Modules {
        let templates = BTreeMap::new();
        let mut l = Lowerer::new(&templates);
        l.place = Place::Device;
        let element = node("fp8.e4m3", vec![]);
        let global = node(
            "val",
            vec![node(
                "stdlib.gpu.memory.type.Global",
                vec![node("test.count", vec![]), element.clone()],
            )],
        );
        let shared = node(
            "val",
            vec![node("stdlib.gpu.memory.type.Shared", vec![element; 9])],
        );
        let mut inputs = vec![];
        let buffer = l.input(&global, &mut inputs).unwrap();
        let count = l.input(&scalar("u64"), &mut inputs).unwrap();
        let index = l.input(&scalar("u64"), &mut inputs).unwrap();
        let layout_ty = node(
            "val",
            vec![node(
                "stdlib.gpu.memory.type.SharedLayout",
                vec![node(
                    "list.Cons",
                    vec![node("test.slot", vec![]), node("list.Nil", vec![])],
                )],
            )],
        );
        let layout = l
            .emit(
                &layout_ty,
                format!(
                    "catena_add_slot(catena_layout<0>{{}},0,sizeof(catena_fp8_e4m3_t),{})",
                    expr(&count).unwrap()
                ),
            )
            .unwrap();
        let block = value(
            node(
                "val",
                vec![node(
                    "stdlib.gpu.geometry.type.Block",
                    vec![node("test", vec![]); 3],
                )],
            ),
            "catena_block{}",
        );
        let slot = l
            .lower_operation(
                "stdlib.gpu.memory.shared_slot",
                vec![value(scalar("u64"), "0"), layout, block, count],
                std::slice::from_ref(&shared),
            )
            .unwrap()
            .remove(0);
        let loaded = l
            .lower_operation(
                "stdlib.gpu.memory.global_read_unsafe",
                vec![buffer.clone(), index.clone()],
                &[scalar("fp8.e4m3")],
            )
            .unwrap()
            .remove(0);
        l.lower_operation(
            "stdlib.gpu.memory.shared_write",
            vec![slot.clone(), index.clone(), loaded],
            &[],
        )
        .unwrap();
        l.lower_operation("stdlib.gpu.barriers.sync", vec![], &[])
            .unwrap();
        let loaded = l
            .lower_operation(
                "stdlib.gpu.memory.shared_read",
                vec![slot, index.clone()],
                &[scalar("fp8.e4m3")],
            )
            .unwrap()
            .remove(0);
        l.lower_operation(
            "stdlib.gpu.memory.global_write",
            vec![buffer, index, loaded],
            &[],
        )
        .unwrap();
        l.modules.kernels.insert(
            "stage".into(),
            Function {
                symbol: "stage".into(),
                inputs,
                outputs: vec![],
                body: l.body,
            },
        );
        l.modules
    }

    #[test]
    fn memory_only_modules_track_support_on_cuda_and_hip() {
        let modules = memory_module();
        assert!(modules.fp8 && !modules.bf16);
        let source = render_runtime_module(&modules, GpuDialect::Cuda)
            .unwrap()
            .source;
        assert!(source.contains("catena_slot<catena_fp8_e4m3_t>"));
        assert!(source.contains("catena_shared_view<catena_fp8_e4m3_t>"));
        assert!(source.contains("__syncthreads();"));
        assert!(!source.contains("catena_bf16"));
        let hip = render_runtime_module(&modules, GpuDialect::Hip)
            .unwrap()
            .source;
        assert!(hip.contains("catena_shared_view<catena_fp8_e4m3_t>"));
        assert!(!hip.contains("cuda_fp8.h"));
        let mut bad = modules;
        bad.fp8 = false;
        assert!(validate::validate(&bad).is_err());
    }

    #[test]
    #[ignore = "requires CUDA toolkit nvcc; host-only comparison with CUDA FP8 SDK, no GPU required"]
    fn portable_conversion_matches_cuda_sdk() {
        use std::{fs, process::Command};
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("conversion.cu");
        fs::write(
            &source,
            format!(
                "#include <cstdint>\n#include <initializer_list>\n{}\n{}",
                include_str!("fp8_portable.h"),
                include_str!("fp8_portable_test.cu")
            ),
        )
        .unwrap();
        let binary = directory.path().join("conversion");
        let built = Command::new("nvcc")
            .args(["-O2", "-std=c++17"])
            .arg(source)
            .arg("-o")
            .arg(&binary)
            .output()
            .unwrap();
        assert!(
            built.status.success(),
            "{}",
            String::from_utf8_lossy(&built.stderr)
        );
        assert!(Command::new(binary).status().unwrap().success());
    }

    #[test]
    #[ignore = "requires the CUDA toolkit and nvcc, without a GPU"]
    fn cuda_toolkit_compiles_shared_e4m3_staging_for_sm80() {
        let module = render_runtime_module(&memory_module(), GpuDialect::Cuda).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("stage.cu");
        std::fs::write(&file, module.source).unwrap();
        let output = std::process::Command::new("nvcc")
            .args(["-std=c++17", "-arch=sm_80", "--fmad=false", "-c"])
            .arg(file)
            .arg("-o")
            .arg(dir.path().join("stage.o"))
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
