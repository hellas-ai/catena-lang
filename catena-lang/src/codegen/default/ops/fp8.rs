//! E4M3 is a storage type. Arithmetic uses explicit BF16/F32 conversions.
use super::super::{
    CodegenError, Lowerer, expr, invalid,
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
    use CType::*;
    if op == "fp8.e4m3.size" || op == "fp8.e4m3x4.size" {
        let ty = single_output(outputs)?;
        if !runtime_args(args).is_empty() || runtime(&ty)? != Some(U32) {
            return Err(invalid(op, "E4M3 size requires unit and a u32 size result"));
        }
        l.modules.fp8 = true;
        let value = l.emit(
            &ty,
            if op == "fp8.e4m3.size" {
                "sizeof(catena_fp8_e4m3_t)"
            } else {
                "sizeof(catena_fp8_e4m3x4_t)"
            },
        )?;
        return results(l, outputs, vec![value]);
    }
    if op == "fp8.e4m3x4.pack" {
        let ty = single_output(outputs)?;
        let args = runtime_args(args);
        if runtime(&ty)? != Some(Fp8E4m3x4)
            || args.len() != 4
            || args
                .iter()
                .any(|a| runtime(&a.ty).ok().flatten() != Some(F32))
        {
            return Err(invalid(op, "packed E4M3 requires four F32 values"));
        }
        let xs = args.iter().map(expr).collect::<Result<Vec<_>, _>>()?;
        l.modules.fp8 = true;
        let value = l.emit(&ty, format!("catena_fp8_pack4({})", xs.join(",")))?;
        return results(l, outputs, vec![value]);
    }
    let (input, output, helper) = match op {
        "f32.to-fp8.e4m3" => (F32, Fp8E4m3, "catena_fp8_e4m3_from_f32"),
        "fp8.e4m3.to-f32" => (Fp8E4m3, F32, "catena_fp8_e4m3_to_f32"),
        "bf16.to-fp8.e4m3" => (Bf16, Fp8E4m3, "catena_fp8_e4m3_from_bf16"),
        "fp8.e4m3.to-bf16" => (Fp8E4m3, Bf16, "catena_fp8_e4m3_to_bf16"),
        _ => return Err(CodegenError::Unsupported(op.into())),
    };
    let ty = single_output(outputs)?;
    let args = runtime_args(args);
    let [arg] = args.as_slice() else {
        return Err(invalid(op, "E4M3 conversion requires one operand"));
    };
    if runtime(&arg.ty)? != Some(input.clone()) || runtime(&ty)? != Some(output.clone()) {
        return Err(invalid(op, "E4M3 operand or result type mismatch"));
    }
    l.modules.fp8 = true;
    l.modules.bf16 |= input == Bf16 || output == Bf16;
    let value = l.emit(&ty, format!("{helper}({})", expr(arg)?))?;
    results(l, outputs, vec![value])
}
