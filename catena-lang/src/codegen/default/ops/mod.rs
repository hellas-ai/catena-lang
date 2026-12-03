//! Explicit primitive dispatch. Never erase an unknown arrow merely because its
//! result is a proof: assertions, writes and barriers have erased results too.
mod barriers;
mod bf16;
pub(super) mod control;
mod cuda;
mod fp8;
mod geometry;
pub(super) mod launch;
mod math;
mod memory;
mod mma;
mod numeric;
pub(super) mod structure;

use super::{
    CodegenError, Lowerer, invalid,
    ir::*,
    lower_types::{children, runtime as representation},
    values::*,
};

pub(super) fn lower(
    l: &mut Lowerer<'_>,
    op: &str,
    args: Vec<Value>,
    outputs: &[Obj],
) -> Result<Vec<Value>, CodegenError> {
    if matches!(op, "cuda.warp.shuffle-xor-f32" | "cuda.math.exp-f32") {
        return cuda::lower(l, op, &args, outputs);
    }
    if op.starts_with("fp8.e4m3x4.")
        || op.starts_with("fp8.e4m3.")
        || matches!(op, "f32.to-fp8.e4m3" | "bf16.to-fp8.e4m3")
    {
        return fp8::lower(l, op, &args, outputs);
    }
    if op.starts_with("mma.") || op.starts_with("nvfp4.") {
        return mma::lower(l, op, &args, outputs);
    }
    if op.starts_with("wmma.")
        || op.starts_with("bf16.")
        || op.starts_with("bf16x2.")
        || op == "f32.to-bf16"
    {
        l.modules.bf16 = true;
        return bf16::lower(l, op, &args, outputs);
    }
    if op.starts_with("stdlib.numeric.")
        || op.starts_with("type.const.")
        || op.starts_with("const.")
        || op.starts_with("bool.")
        || op == "numeric.u32_subtype_u64"
        || op == "u32.bitcast-f32"
    {
        return numeric::lower(l, op, &args, outputs);
    }
    if op.starts_with("stdlib.math.") {
        return math::lower(l, op, &args, outputs);
    }
    if op.starts_with("stdlib.gpu.geometry.") {
        return geometry::lower(l, op, &args, outputs);
    }
    if op.starts_with("stdlib.gpu.memory.") {
        return memory::lower(l, op, &args, outputs);
    }
    if op == "stdlib.gpu.barriers.sync" {
        return barriers::lower(l, op, &args, outputs);
    }
    match op {
        "unsafe.assume" => {
            if args
                .iter()
                .any(|value| children(&value.ty, "1") != Some(&[]))
            {
                return Err(invalid(op, "assume requires unit"));
            }
            if !matches!(outputs, [ty] if matches!(children(ty, "|-"), Some([_]))) {
                return Err(invalid(op, "assume must return one proof"));
            }
            outputs.iter().map(|ty| l.erased(ty)).collect()
        }
        "unsafe.discard" => {
            let [proof] = args.as_slice() else {
                return Err(invalid(op, "discard requires one proof"));
            };
            if !matches!(children(&proof.ty, "|-"), Some([_])) {
                return Err(invalid(op, "discard requires a proof"));
            }
            if outputs.iter().any(|ty| children(ty, "1").is_none()) {
                return Err(invalid(op, "discard can only return unit"));
            }
            outputs.iter().map(|ty| l.erased(ty)).collect()
        }
        "stdlib.assert.assert_true" => {
            let [value] = args.as_slice() else {
                return Err(invalid(op, "assert_true requires one condition"));
            };
            l.body.push(Instruction::Assert {
                condition: super::expr(value)?.into(),
            });
            outputs.iter().map(|ty| l.erased(ty)).collect()
        }
        "ax-mp" | "stdlib.assert.ax_mp" | "core.and_intro" | "core.and_elim" | "core.truth" => {
            for arg in &args {
                l.erased(&arg.ty)?;
            }
            outputs.iter().map(|ty| l.erased(ty)).collect()
        }
        _ => Err(CodegenError::Unsupported(op.into())),
    }
}

pub(super) fn runtime_args(args: &[Value]) -> Vec<Value> {
    let mut result = Vec::new();
    for arg in args {
        arg.runtime_values(&mut result);
    }
    result
}

/// Fill a primitive's structured results with concrete runtime expressions.
pub(super) fn results(
    l: &Lowerer<'_>,
    outputs: &[Obj],
    values: Vec<Value>,
) -> Result<Vec<Value>, CodegenError> {
    let mut values = values.into_iter();
    let result = outputs
        .iter()
        .map(|ty| l.argument(ty, &mut values))
        .collect::<Result<_, _>>()?;
    if values.next().is_some() {
        return Err(CodegenError::Type("too many primitive results".into()));
    }
    Ok(result)
}

pub(super) fn single_output(outputs: &[Obj]) -> Result<Obj, CodegenError> {
    fn visit(ty: &Obj, found: &mut Vec<Obj>) -> Result<(), CodegenError> {
        if let Some(fields) = children(ty, "*") {
            for field in fields {
                visit(field, found)?;
            }
        } else if representation(ty)?.is_some() {
            found.push(ty.clone());
        }
        Ok(())
    }
    let mut found = vec![];
    for ty in outputs {
        visit(ty, &mut found)?;
    }
    match found.as_slice() {
        [ty] => Ok(ty.clone()),
        _ => Err(CodegenError::Type(format!(
            "expected one runtime result, got {}",
            found.len()
        ))),
    }
}
