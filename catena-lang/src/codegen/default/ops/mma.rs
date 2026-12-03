//! NVIDIA fragments preserve PTX register order without layout conversions.
use super::super::{
    CodegenError, Lowerer, expr, invalid,
    ir::{Instruction, Place, Variable},
    lower_types::{CType, runtime},
    values::*,
};
use super::{results, runtime_args, single_output};

pub(super) fn lower(
    l: &mut Lowerer<'_>,
    op: &str,
    args: &[Value],
    outputs: &[Obj],
) -> Result<Vec<Value>, CodegenError> {
    if l.place != Place::Device {
        return Err(invalid(op, "NVIDIA MMA requires device execution"));
    }
    let ty = single_output(outputs)?;
    let out = runtime(&ty)?.ok_or_else(|| invalid(op, "expected runtime result"))?;
    let args = runtime_args(args);
    let types = args
        .iter()
        .map(|a| runtime(&a.ty))
        .collect::<Result<Vec<_>, _>>()?;
    let xs = args.iter().map(expr).collect::<Result<Vec<_>, _>>()?;
    use CType::*;
    let (expected, inputs, expression) = match op {
        "nvfp4.e2m1x8.from-bits" => (
            Nvfp4E2m1x8,
            vec![Some(U32)],
            format!("catena_nvfp4_e2m1x8_t{{{}}}", xs.join(",")),
        ),
        "nvfp4.ue4m3x4.from-bits" => (
            Nvfp4Ue4m3x4,
            vec![Some(U32)],
            format!("catena_nvfp4_ue4m3x4_t{{{}}}", xs.join(",")),
        ),
        "nvfp4.pack-scales" => (
            U32,
            vec![Some(U32); 4],
            format!("catena_nvfp4_pack_scales({})", xs.join(",")),
        ),
        "nvfp4.f32.bits" => (
            U32,
            vec![Some(F32)],
            format!("__float_as_uint({})", xs.join(",")),
        ),
        "nvfp4.group16.quantize" => (
            Nvfp4Group16,
            [Some(F32)]
                .into_iter()
                .chain([const { Some(Bf16) }; 16])
                .collect(),
            format!("catena_nvfp4_quantize16({})", xs.join(",")),
        ),
        "nvfp4.group16.low" | "nvfp4.group16.high" | "nvfp4.group16.scale" => (
            U32,
            vec![Some(Nvfp4Group16)],
            format!("({}).{}", xs.join(","), op.rsplit_once('.').unwrap().1),
        ),
        "mma.m16n8k64.nvfp4.a.pack" => (
            MmaNvfp4A,
            vec![
                Some(Nvfp4E2m1x8),
                Some(Nvfp4E2m1x8),
                Some(Nvfp4E2m1x8),
                Some(Nvfp4E2m1x8),
                Some(Nvfp4Ue4m3x4),
            ],
            format!("catena_mma_nvfp4_a_pack({})", xs.join(",")),
        ),
        "mma.m16n8k64.nvfp4.b.pack" => (
            MmaNvfp4B,
            vec![Some(Nvfp4E2m1x8), Some(Nvfp4E2m1x8), Some(Nvfp4Ue4m3x4)],
            format!("catena_mma_nvfp4_b_pack({})", xs.join(",")),
        ),
        "mma.m16n8k64.nvfp4-f32" => (
            MmaF32Acc,
            vec![Some(MmaNvfp4A), Some(MmaNvfp4B), Some(MmaF32Acc)],
            String::new(),
        ),
        "mma.m16n8k32.e4m3.a.pack" => (
            MmaFp8A,
            vec![Some(Fp8E4m3x4); 4],
            format!("catena_mma_fp8_a_pack({})", xs.join(",")),
        ),
        "mma.m16n8k32.e4m3.b.pack" => (
            MmaFp8B,
            vec![Some(Fp8E4m3x4); 2],
            format!("catena_mma_fp8_b_pack({})", xs.join(",")),
        ),
        "mma.m16n8k32.e4m3-f32" => (
            MmaF32Acc,
            vec![Some(MmaFp8A), Some(MmaFp8B), Some(MmaF32Acc)],
            String::new(),
        ),
        "mma.m16n8k16.bf16.a.pack" => (
            MmaBf16A,
            vec![Some(Bf16x2); 4],
            format!("catena_mma_a_pack({})", xs.join(",")),
        ),
        "mma.m16n8k16.bf16.b.pack" => (
            MmaBf16B,
            vec![Some(Bf16x2); 2],
            format!("catena_mma_b_pack({})", xs.join(",")),
        ),
        "mma.m16n8k16.f32.acc.pack" => (
            MmaF32Acc,
            vec![Some(F32); 4],
            format!("catena_mma_f32_acc_t{{{{{}}}}}", xs.join(",")),
        ),
        "mma.m16n8k16.f32.acc.zero" => (
            MmaF32Acc,
            vec![],
            "catena_mma_f32_acc_t{{0.0f,0.0f,0.0f,0.0f}}".into(),
        ),
        "mma.m16n8k16.f32.acc.get" => (
            F32,
            vec![Some(MmaF32Acc), Some(U32)],
            format!("catena_mma_acc_get({})", xs.join(",")),
        ),
        "mma.m16n8k16.bf16-f32" => (
            MmaF32Acc,
            vec![Some(MmaBf16A), Some(MmaBf16B), Some(MmaF32Acc)],
            String::new(),
        ),
        _ => return Err(CodegenError::Unsupported(op.into())),
    };
    if types != inputs || out != expected {
        return Err(invalid(op, "NVIDIA MMA operand or result type mismatch"));
    }
    l.modules.bf16 = true;
    l.modules.nvidia_mma = true;
    let fp8 = op.starts_with("mma.m16n8k32.");
    l.modules.fp8 |= fp8;
    l.modules.nvidia_fp8_mma |= fp8;
    l.modules.nvidia_nvfp4 |= op.starts_with("nvfp4.") || op.starts_with("mma.m16n8k64.");
    let operands = match op {
        "mma.m16n8k16.bf16-f32" => Some((MmaBf16A, MmaBf16B)),
        "mma.m16n8k32.e4m3-f32" => Some((MmaFp8A, MmaFp8B)),
        "mma.m16n8k64.nvfp4-f32" => Some((MmaNvfp4A, MmaNvfp4B)),
        _ => None,
    };
    let v = if let Some((a, b)) = operands {
        let name = l.fresh("v");
        let variable = |name: &str, ty| Variable {
            name: name.into(),
            ty,
        };
        l.body.push(Instruction::NvidiaMma {
            result: variable(&name, MmaF32Acc),
            a: variable(xs[0], a),
            b: variable(xs[1], b),
            accumulator: variable(xs[2], MmaF32Acc),
        });
        Value {
            ty,
            repr: Repr::Runtime(name),
        }
    } else {
        l.emit(&ty, expression)?
    };
    results(l, outputs, vec![v])
}
