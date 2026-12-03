//! CUDA device intrinsics. Shuffles require a full, converged warp.
use super::super::{
    CodegenError, Lowerer, expr, invalid,
    ir::Place,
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
        return Err(invalid(op, "CUDA intrinsic requires device execution"));
    }
    let ty = single_output(outputs)?;
    let args = runtime_args(args);
    if op == "cuda.math.exp-f32" {
        if args.len() != 1
            || runtime(&args[0].ty)? != Some(CType::F32)
            || runtime(&ty)? != Some(CType::F32)
        {
            return Err(invalid(
                op,
                "CUDA exponential requires one F32 operand and result",
            ));
        }
        l.modules.cuda_intrinsics = true;
        let result = l.emit(&ty, format!("__expf({})", expr(&args[0])?))?;
        return results(l, outputs, vec![result]);
    }
    if args.len() != 2
        || runtime(&args[0].ty)? != Some(CType::F32)
        || runtime(&args[1].ty)? != Some(CType::U32)
        || runtime(&ty)? != Some(CType::F32)
    {
        return Err(invalid(
            op,
            "CUDA shuffle requires F32 and U32 operands and an F32 result",
        ));
    }
    let value = expr(&args[0])?;
    let mask = expr(&args[1])?;
    l.modules.cuda_intrinsics = true;
    let result = l.emit(
        &ty,
        format!("__shfl_xor_sync(0xffffffffu,{value},{mask},32)"),
    )?;
    results(l, outputs, vec![result])
}

#[cfg(test)]
mod tests {
    use super::super::super::*;
    fn scalar(s: &str) -> Obj {
        node("val", vec![node(s, vec![])])
    }
    #[test]
    fn shuffle_checks_execution_and_operand_types() {
        let templates = BTreeMap::new();
        let value = |ty: &str| Value {
            ty: scalar(ty),
            repr: Repr::Runtime("v".into()),
        };
        let mut lower = Lowerer::new(&templates);
        let op = "cuda.warp.shuffle-xor-f32";
        assert!(
            lower
                .lower_operation(op, vec![value("f32"), value("u32")], &[scalar("f32")])
                .is_err()
        );
        lower.place = Place::Device;
        for args in [
            vec![],
            vec![value("f32")],
            vec![value("f32"), value("u64")],
            vec![value("u32"), value("u32")],
        ] {
            assert!(lower.lower_operation(op, args, &[scalar("f32")]).is_err());
        }
        lower
            .lower_operation(op, vec![value("f32"), value("u32")], &[scalar("f32")])
            .unwrap();
        assert!(lower.modules.cuda_intrinsics);
        let exp = "cuda.math.exp-f32";
        assert!(
            lower
                .lower_operation(exp, vec![value("u32")], &[scalar("f32")])
                .is_err()
        );
        assert!(
            lower
                .lower_operation(exp, vec![], &[scalar("f32")])
                .is_err()
        );
        lower
            .lower_operation(exp, vec![value("f32")], &[scalar("f32")])
            .unwrap();
    }
}
