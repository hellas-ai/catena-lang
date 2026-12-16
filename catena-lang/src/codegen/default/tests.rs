use super::lower_types::CType;
use super::*;

fn scalar(name: &str) -> Obj {
    node("val", vec![node(name, vec![])])
}
fn proof() -> Obj {
    node("|-", vec![node("test.proposition", vec![])])
}
fn value(ty: Obj, name: &str) -> Value {
    Value {
        ty,
        repr: Repr::Runtime(name.into()),
    }
}
fn lowerer<'a>(templates: &'a BTreeMap<Operation, Template>) -> Lowerer<'a> {
    Lowerer::new(templates)
}

#[test]
fn wmma_mma_is_typed_and_rejects_host_or_invalid_operands() {
    let templates = BTreeMap::new();
    let mut l = lowerer(&templates);
    let args = vec![
        value(scalar("wmma.bf16x16"), "a"),
        value(scalar("wmma.bf16x16"), "b"),
        value(scalar("wmma.f32x8"), "acc"),
    ];
    let output = [scalar("wmma.f32x8")];
    assert!(
        l.lower_operation("wmma.mma-bf16-f32", args.clone(), &output)
            .is_err()
    );
    l.place = Place::Device;
    let mut bad = args.clone();
    bad[0] = value(scalar("f32"), "wrong");
    assert!(
        l.lower_operation("wmma.mma-bf16-f32", bad, &output)
            .is_err()
    );
    assert!(l.body.is_empty());
    let output = l
        .lower_operation("wmma.mma-bf16-f32", args, &output)
        .unwrap();
    let [
        Instruction::WmmaMma {
            result,
            a,
            b,
            accumulator,
        },
    ] = l.body.as_slice()
    else {
        panic!("MMA should have explicit IR");
    };
    assert_eq!(expr(&output[0]).unwrap(), result.name);
    assert_eq!(
        (a.name.as_str(), b.name.as_str(), accumulator.name.as_str()),
        ("a", "b", "acc")
    );
}

#[test]
fn only_mma_kernels_specialize_and_host_dispatch_reaches_nested_launches() {
    let variable = |name: &str, ty| Variable {
        name: name.into(),
        ty,
    };
    let inputs = vec![
        variable("a", CType::WmmaBf16x16),
        variable("b", CType::WmmaBf16x16),
        variable("acc", CType::WmmaF32x8),
    ];
    let mma = Instruction::WmmaMma {
        result: variable("result", CType::WmmaF32x8),
        a: inputs[0].clone(),
        b: inputs[1].clone(),
        accumulator: inputs[2].clone(),
    };
    let nested = |body| Instruction::For {
        index: "i".into(),
        index_type: CType::U32,
        end: "2".into(),
        body: vec![Instruction::If {
            condition: "true".into(),
            yes: body,
            no: vec![],
        }],
    };
    let launch = |kernel: &str, arguments| Instruction::Launch {
        kernel: kernel.into(),
        grid: "grid".into(),
        shared_bytes: "shared".into(),
        arguments,
    };
    let mut modules = Modules {
        bf16: true,
        wmma: true,
        ..Default::default()
    };
    modules.kernels.insert(
        "mma_kernel".into(),
        Function {
            symbol: "mma_kernel".into(),
            inputs: inputs.clone(),
            outputs: vec![],
            body: vec![nested(vec![mma])],
        },
    );
    modules.kernels.insert(
        "fragment_kernel".into(),
        Function {
            symbol: "fragment_kernel".into(),
            inputs: vec![],
            outputs: vec![],
            body: vec![Instruction::Let(
                variable("zero", CType::WmmaF32x8),
                "catena_wmma_zero()".into(),
            )],
        },
    );
    let arguments = inputs.iter().map(|v| v.name.clone()).collect::<Vec<_>>();
    modules.functions.insert(
        "host".into(),
        Function {
            symbol: "host".into(),
            inputs: vec![],
            outputs: vec![],
            body: vec![
                nested(vec![launch("mma_kernel", arguments.clone())]),
                launch("fragment_kernel", vec![]),
                launch("mma_kernel", arguments),
            ],
        },
    );
    for dialect in [GpuDialect::Hip, GpuDialect::Cuda] {
        let source = render_runtime_module(&modules, dialect).unwrap().source;
        assert_eq!(
            source.matches("template<bool CatenaWmmaEmulate>").count(),
            1
        );
        assert!(source.contains("catena_wmma_mma<CatenaWmmaEmulate>(a,b,acc)"));
        assert!(!source.contains("bool catena_wmma_emulate"));
        assert_eq!(
            source
                .matches("if (catena_wmma_emulation_enabled())")
                .count(),
            2
        );
        assert_eq!(
            source
                .matches("mma_kernel<true><<<grid.blocks,grid.threads,shared>>>(a, b, acc)")
                .count(),
            2
        );
        assert_eq!(
            source
                .matches("mma_kernel<false><<<grid.blocks,grid.threads,shared>>>(a, b, acc)")
                .count(),
            2
        );
        assert!(source.contains("fragment_kernel<<<grid.blocks,grid.threads,shared>>>()"));
        assert!(!source.contains("fragment_kernel<true>"));
        let check = match dialect {
            GpuDialect::Hip => "catena_gpu_check(hipGetLastError());",
            GpuDialect::Cuda => "catena_gpu_check(cudaGetLastError());",
        };
        assert_eq!(source.matches(check).count(), 3);
    }
}

#[test]
fn generic_entrypoint_interfaces_fail_during_codegen() {
    use crate::pass::record_boundary_sizes::OperationWithBoundarySizes;
    use open_hypergraphs::lax::OpenHypergraph;

    let generic = node("val", vec![Tree::Leaf(0, ())]);
    for ty in [generic.clone(), node("*", vec![scalar("u32"), generic])] {
        for is_input in [true, false] {
            let (sources, targets) = if is_input {
                (vec![Tree::Leaf(1, ()), ty.clone()], vec![])
            } else {
                (vec![Tree::Leaf(1, ())], vec![ty.clone()])
            };
            let term = OpenHypergraph::singleton(
                OperationWithBoundarySizes {
                    operation: "meta.test".parse().unwrap(),
                    source_sizes: vec![1; sources.len()],
                    target_sizes: vec![1; targets.len()],
                },
                sources,
                targets,
            );
            let terms = BTreeMap::from([(
                TheoryId("program".parse().unwrap()),
                BTreeMap::from([("test".parse().unwrap(), term)]),
            )]);
            assert!(matches!(
                codegen(&terms, GpuDialect::Cuda),
                Err(CodegenError::NoRuntimeRepresentation(actual)) if actual == ty
            ));
        }
    }
}

#[test]
fn generic_witness_helpers_remain_available_without_runtime_exports() {
    use crate::pass::record_boundary_sizes::OperationWithBoundarySizes;
    use open_hypergraphs::lax::OpenHypergraph;

    let term = OpenHypergraph::singleton(
        OperationWithBoundarySizes {
            operation: "meta.test".parse().unwrap(),
            source_sizes: vec![1],
            target_sizes: vec![1],
        },
        vec![Tree::Leaf(0, ())],
        vec![proof()],
    );
    let terms = BTreeMap::from([(
        TheoryId("program".parse().unwrap()),
        BTreeMap::from([("test.helper".parse().unwrap(), term)]),
    )]);
    let modules = lower_to_ir(&terms).unwrap();
    assert!(modules.exports.is_empty());
}

#[test]
fn unresolved_runtime_type_has_no_runtime_representation() {
    let ty = Tree::Leaf(0, ());
    assert!(matches!(
        runtime(&node("val", vec![ty.clone()])),
        Err(CodegenError::NoRuntimeRepresentation(actual)) if actual == ty
    ));
}

#[test]
fn meta_forwards_data_and_rejects_runtime_invention() {
    let templates = BTreeMap::new();
    let mut l = lowerer(&templates);
    let ty = scalar("u32");
    let input = value(ty.clone(), "input");
    let symbol = Tree::Leaf(99, ());
    let result = l
        .lower_operation("meta.test", vec![input.clone()], &[ty.clone(), symbol])
        .unwrap();
    assert_eq!(expr(&result[0]).unwrap(), "input");
    assert!(l.body.is_empty());
    assert!(
        l.lower_operation("meta.test", vec![input], &[ty.clone(), ty])
            .is_err()
    );
}

#[test]
fn unknown_erased_arrows_are_errors() {
    let templates = BTreeMap::new();
    let mut l = lowerer(&templates);
    for op in [
        "unknown.effect",
        "smolcat.apply.2.unknown.pack",
        "stdlib.numeric.unknown",
        "stdlib.runtime.global_own_u64",
        "stdlib.gpu.scheduling.unknown",
    ] {
        assert!(l.lower_operation(op, vec![], &[proof()]).is_err(), "{op}");
    }
}

#[test]
fn writes_assertions_and_barriers_survive_proof_erasure() {
    let templates = BTreeMap::new();
    let mut l = lowerer(&templates);
    l.lower_operation(
        "stdlib.assert.assert_true",
        vec![value(scalar("bool"), "condition")],
        &[proof()],
    )
    .unwrap();
    assert!(
        l.lower_operation("stdlib.gpu.barriers.sync", vec![], &[proof()])
            .is_err()
    );
    l.place = Place::Device;
    let memory = node(
        "val",
        vec![node(
            "stdlib.gpu.memory.type.Global",
            vec![Tree::Leaf(0, ()), node("u32", vec![])],
        )],
    );
    l.lower_operation(
        "stdlib.gpu.memory.global_write",
        vec![
            value(memory, "buffer"),
            value(scalar("u64"), "index"),
            value(scalar("u32"), "item"),
            Value::erased(proof()),
        ],
        &[node("1", vec![])],
    )
    .unwrap();
    l.lower_operation("stdlib.gpu.barriers.sync", vec![], &[proof()])
        .unwrap();
    assert!(l.body.iter().any(
        |i| matches!(i,Instruction::Store {buffer,index,value} if buffer.name=="buffer" && index.name=="index" && value.name=="item")
    ));
    assert!(l.body.iter().any(|i| matches!(i, Instruction::Sync)));
    assert!(
        l.body
            .iter()
            .any(|i| matches!(i,Instruction::Assert {condition} if condition=="condition"))
    );
}

#[test]
fn unsafe_global_read_loads_on_device_without_thread_or_permissions() {
    for kind in ["u32", "u64", "f32"] {
        let templates = BTreeMap::new();
        let mut l = lowerer(&templates);
        l.place = Place::Device;
        let buffer = node(
            "val",
            vec![node(
                "stdlib.gpu.memory.type.Global",
                vec![Tree::Leaf(0, ()), node(kind, vec![])],
            )],
        );
        let index = node(
            "val",
            vec![node("stdlib.gpu.memory.type.Ix", vec![Tree::Leaf(0, ())])],
        );
        let result = l
            .lower_operation(
                "stdlib.gpu.memory.global_read_unsafe",
                vec![
                    value(buffer.clone(), "buffer"),
                    value(index.clone(), "index"),
                ],
                &[scalar(kind)],
            )
            .unwrap();
        assert_eq!(result.len(), 1);
        assert!(
            matches!(&l.body[0], Instruction::Assert { condition } if condition == "index < buffer.count")
        );
        assert!(
            matches!(&l.body[1], Instruction::Load { result: loaded, buffer, index }
            if loaded.name == expr(&result[0]).unwrap()
                && buffer.ty == CType::Global(Box::new(runtime(&scalar(kind)).unwrap().unwrap()))
                && index.ty == CType::U64)
        );
        l.modules.kernels.insert(
            "read".into(),
            Function {
                symbol: "read".into(),
                inputs: vec![
                    Variable {
                        name: "buffer".into(),
                        ty: runtime(&buffer).unwrap().unwrap(),
                    },
                    Variable {
                        name: "index".into(),
                        ty: runtime(&index).unwrap().unwrap(),
                    },
                ],
                outputs: vec![],
                body: l.body,
            },
        );
        for dialect in [GpuDialect::Hip, GpuDialect::Cuda] {
            let source = render_runtime_module(&l.modules, dialect).unwrap().source;
            assert!(source.contains("catena_assert(index < buffer.count);"));
            assert!(source.contains("= buffer.data[index];"));
        }
    }
}

#[test]
fn unsafe_global_read_rejects_host_execution_and_missing_operands() {
    let templates = BTreeMap::new();
    let mut l = lowerer(&templates);
    let buffer = node(
        "val",
        vec![node(
            "stdlib.gpu.memory.type.Global",
            vec![Tree::Leaf(0, ()), node("u64", vec![])],
        )],
    );
    let args = vec![value(buffer, "buffer"), value(scalar("u64"), "index")];
    assert!(matches!(l.lower_operation(
        "stdlib.gpu.memory.global_read_unsafe", args.clone(), &[scalar("u64")],
    ), Err(CodegenError::Invalid { reason, .. }) if reason == "requires device execution"));
    assert!(l.body.is_empty());
    l.place = Place::Device;
    assert!(matches!(l.lower_operation(
        "stdlib.gpu.memory.global_read_unsafe", args[..1].to_vec(), &[scalar("u64")],
    ), Err(CodegenError::Invalid { reason, .. }) if reason == "invalid read operands"));
    assert!(l.body.is_empty());
}

#[test]
fn fold_emits_loop_and_preserves_carried_state() {
    for (op, kind) in [
        ("core.fold.bounded", "u32"),
        ("core.fold.trace", "u32"),
        ("core.fold.bounded_u64", "u64"),
        ("core.fold.trace_u64", "u64"),
    ] {
        let templates = BTreeMap::new();
        let mut l = lowerer(&templates);
        let ty = scalar(kind);
        let domain = node("*", vec![ty.clone(), ty.clone()]);
        let callback = Value {
            ty: node("val", vec![node("->", vec![domain, ty.clone()])]),
            repr: Repr::Function("stdlib.numeric.+".parse().unwrap()),
        };
        let mut args = vec![
            value(ty.clone(), "end"),
            value(ty.clone(), "initial"),
            Value::erased(node("1", vec![])),
            callback,
            Value::erased(proof()),
        ];
        let mut outputs = vec![ty, proof()];
        if op.contains("trace") {
            args.push(Value::erased(proof()));
            outputs.push(proof());
        }
        let result = l.lower_operation(op, args, &outputs).unwrap();
        assert_eq!(result.len(), outputs.len());
        let Instruction::For {
            body, index_type, ..
        } = l.body.last().unwrap()
        else {
            panic!("expected loop")
        };
        assert!(
            body.iter()
                .any(|i| matches!(i,Instruction::Let(_,s) if s.contains(" + ")))
        );
        assert!(matches!(body.last(), Some(Instruction::Assign(..))));
        assert_eq!(*index_type, runtime(&scalar(kind)).unwrap().unwrap());
    }
}

#[test]
fn launch_captures_values_and_emits_both_dialects() {
    let templates = BTreeMap::new();
    let mut l = lowerer(&templates);
    let grid_type = node(
        "val",
        vec![node(
            "stdlib.gpu.geometry.type.Grid",
            vec![Tree::Leaf(0, ()), Tree::Leaf(1, ())],
        )],
    );
    let shared_type = node(
        "val",
        vec![node(
            "stdlib.gpu.memory.type.SharedLayout",
            vec![node("list.Nil", vec![])],
        )],
    );
    let unit = node("1", vec![]);
    let flag = scalar("bool");
    let callback = Value {
        ty: node("val", vec![node("->", vec![flag.clone(), proof()])]),
        repr: Repr::Function("stdlib.assert.assert_true".parse().unwrap()),
    };
    let result = l
        .lower_operation(
            "unsafe.launch_shared",
            vec![
                value(grid_type, "host_grid"),
                value(shared_type, "host_layout"),
                value(flag, "host_flag"),
                callback,
            ],
            &[unit],
        )
        .unwrap();
    assert!(matches!(result[0].repr, Repr::Erased));
    assert_eq!(l.place, Place::Host);
    let kernel = l.modules.kernels.values().next().unwrap();
    assert_eq!(kernel.inputs.len(), 2);
    assert!(
        matches!(&kernel.body[0],Instruction::Assert {condition} if condition.starts_with("capture"))
    );
    let Instruction::Launch {
        shared_bytes,
        arguments,
        ..
    } = &l.body[0]
    else {
        panic!("launch was erased")
    };
    assert_eq!(shared_bytes, "host_layout.bytes");
    assert_eq!(arguments, &["host_grid", "host_flag"]);
    let repeated = l
        .lower_operation(
            "unsafe.launch_shared",
            vec![
                value(
                    node(
                        "val",
                        vec![node(
                            "stdlib.gpu.geometry.type.Grid",
                            vec![Tree::Leaf(5, ()), Tree::Leaf(6, ())],
                        )],
                    ),
                    "second_grid",
                ),
                value(
                    node(
                        "val",
                        vec![node(
                            "stdlib.gpu.memory.type.SharedLayout",
                            vec![node("list.Nil", vec![])],
                        )],
                    ),
                    "second_layout",
                ),
                value(scalar("bool"), "second_flag"),
                Value {
                    ty: node("val", vec![node("->", vec![scalar("bool"), proof()])]),
                    repr: Repr::Function("stdlib.assert.assert_true".parse().unwrap()),
                },
            ],
            &[node("1", vec![])],
        )
        .unwrap();
    assert!(matches!(repeated[0].repr, Repr::Erased));
    assert_eq!(
        l.modules.kernels.len(),
        1,
        "runtime captures must not specialize device code"
    );
    let Instruction::Launch { arguments, .. } = &l.body[1] else {
        panic!("missing repeated launch")
    };
    assert_eq!(arguments, &["second_grid", "second_flag"]);
    l.modules.functions.insert(
        "entry".into(),
        Function {
            symbol: "entry".into(),
            inputs: vec![],
            outputs: vec![],
            body: l.body,
        },
    );
    for dialect in [GpuDialect::Hip, GpuDialect::Cuda] {
        let source = render_runtime_module(&l.modules, dialect).unwrap().source;
        assert!(source.contains(
            "<<<host_grid.blocks,host_grid.threads,host_layout.bytes>>>(host_grid, host_flag)"
        ));
        assert!(source.contains(dialect.synchronize_fn()));
    }
}

#[test]
fn integer_conversion_and_ceil_div_lower() {
    let templates = BTreeMap::new();
    let mut l = lowerer(&templates);
    l.lower_operation(
        "stdlib.numeric.u32_to_f32",
        vec![value(scalar("u32"), "x")],
        &[scalar("f32")],
    )
    .unwrap();
    l.lower_operation(
        "stdlib.numeric.ceil_div_u64",
        vec![
            value(scalar("u64"), "n"),
            value(scalar("u64"), "d"),
            Value::erased(proof()),
        ],
        &[scalar("u64"), proof()],
    )
    .unwrap();
    assert!(
        l.body
            .iter()
            .any(|i| matches!(i, Instruction::Assert { condition } if condition == "d != 0"))
    );
}

#[test]
fn math_primitives_lower_and_reject_invalid_interfaces() {
    let templates = BTreeMap::new();
    for (op, inputs, output, expected) in [
        ("f32_bits", vec!["f32"], "u32", "catena_f32_bitcast_u32(x0)"),
        (
            "from_bits",
            vec!["u32"],
            "f32",
            "catena_u32_bitcast_f32(x0)",
        ),
        (
            "round_to_u32",
            vec!["f32"],
            "u32",
            "catena_round_to_u32(x0)",
        ),
        ("shift_right", vec!["u32", "u32"], "u32", "(x0 >> x1)"),
    ] {
        let name = format!("stdlib.math.{op}");
        let args = inputs
            .iter()
            .enumerate()
            .map(|(i, ty)| value(scalar(ty), &format!("x{i}")))
            .collect::<Vec<_>>();
        let mut l = lowerer(&templates);
        l.lower_operation(&name, args.clone(), &[scalar(output)])
            .unwrap();
        assert!(l.body.iter().any(|instruction| matches!(instruction,
            Instruction::Let(_, expression) if expression == expected)));
        if op == "shift_right" {
            assert!(l.body.iter().any(|instruction| matches!(instruction,
                Instruction::Assert { condition } if condition == "x1 < 32")));
        }
        assert!(l.lower_operation(&name, vec![], &[scalar(output)]).is_err());
        assert!(
            l.lower_operation(&name, args.clone(), &[scalar("bool")])
                .is_err()
        );
        let mut wrong = args;
        wrong[0] = value(scalar("u64"), "wrong");
        assert!(l.lower_operation(&name, wrong, &[scalar(output)]).is_err());
    }
    for dialect in [GpuDialect::Hip, GpuDialect::Cuda] {
        let source = prelude::render(dialect);
        assert!(source.contains("__host__ __device__ inline uint32_t catena_round_to_u32"));
        assert!(source.contains("__host__ __device__ inline uint32_t catena_f32_bitcast_u32"));
    }
}

#[test]
fn kernel_allocation_is_rejected() {
    let templates = BTreeMap::new();
    let mut l = lowerer(&templates);
    let bytes = scalar("u64");
    let mem = node("val", vec![node("mem", vec![node("cap.own", vec![])])]);
    let kernel = Value {
        ty: node("val", vec![node("->", vec![bytes.clone(), mem])]),
        repr: Repr::Function("stdlib.gpu.memory.allocate".parse().unwrap()),
    };
    let grid = node(
        "val",
        vec![node(
            "stdlib.gpu.geometry.type.Grid",
            vec![Tree::Leaf(0, ()), Tree::Leaf(1, ())],
        )],
    );
    let error = l
        .lower_operation(
            "unsafe.launch",
            vec![value(grid, "grid"), value(bytes, "bytes"), kernel],
            &[node("1", vec![])],
        )
        .unwrap_err();
    assert!(matches!(error, CodegenError::Invalid { op, reason }
        if op == "stdlib.gpu.memory.allocate" && reason == "allocation requires host execution"));
    assert!(l.modules.kernels.is_empty());
    assert!(!l.body.iter().any(|instruction| matches!(instruction,
        Instruction::Let(_, expression) if expression.contains("catena_allocate"))));
}

#[test]
fn memory_conversions_allocation_and_free_use_current_namespace() {
    let templates = BTreeMap::new();
    let mut l = lowerer(&templates);
    let mem = node("val", vec![node("mem", vec![node("cap.own", vec![])])]);
    let global = node(
        "val",
        vec![node(
            "stdlib.gpu.memory.type.Global",
            vec![Tree::Leaf(0, ()), node("u64", vec![])],
        )],
    );
    l.lower_operation(
        "stdlib.gpu.memory.allocate",
        vec![value(scalar("u64"), "bytes"), Value::erased(proof())],
        &[mem.clone()],
    )
    .unwrap();
    l.lower_operation(
        "stdlib.gpu.memory.global_own_u64",
        vec![value(mem.clone(), "memory"), value(scalar("u64"), "count")],
        &[global.clone(), proof()],
    )
    .unwrap();
    let outputs = [node(
        "*",
        vec![scalar("u64"), node("*", vec![global.clone(), proof()])],
    )];
    let cast = l
        .lower_operation(
            "stdlib.gpu.memory.mem_cast_own_u64",
            vec![value(mem.clone(), "memory")],
            &outputs,
        )
        .unwrap();
    assert_eq!(ops::runtime_args(&cast).len(), 2);
    l.lower_operation(
        "stdlib.gpu.memory.global_cast_equal_own",
        vec![
            value(global.clone(), "buffer"),
            value(scalar("u64"), "count"),
        ],
        &[global.clone(), proof()],
    )
    .unwrap();
    l.lower_operation(
        "stdlib.gpu.memory.global_u64_to_mem",
        vec![value(global.clone(), "buffer")],
        &[mem],
    )
    .unwrap();
    l.lower_operation(
        "stdlib.gpu.memory.free",
        vec![value(global, "buffer"), Value::erased(proof())],
        &[node("1", vec![])],
    )
    .unwrap();
    assert!(matches!(l.body.last(), Some(Instruction::Free { .. })));
    l.modules.functions.insert(
        "entry".into(),
        Function {
            symbol: "entry".into(),
            inputs: vec![],
            outputs: vec![],
            body: l.body,
        },
    );
    for dialect in [GpuDialect::Hip, GpuDialect::Cuda] {
        let source = render_runtime_module(&l.modules, dialect).unwrap().source;
        assert!(source.contains(dialect.device_alloc_fn()));
        assert!(source.contains(&format!("{}(buffer.data)", dialect.device_free_fn())));
        assert!(source.contains("uint64_t count"));
    }
}

#[test]
fn converted_conditionals_inline_distinct_captured_branches() {
    for op in ["core.ifc", "core.if_guardedc"] {
        let templates = BTreeMap::new();
        let mut l = lowerer(&templates);
        let ty = scalar("u32");
        let function_ty = node(
            "val",
            vec![node(
                "->",
                vec![node("*", vec![ty.clone(), ty.clone()]), ty.clone()],
            )],
        );
        let function = |name: &str| Value {
            ty: function_ty.clone(),
            repr: Repr::Function(name.parse().unwrap()),
        };
        let mut args = vec![
            value(scalar("bool"), "condition"),
            value(ty.clone(), "context"),
            value(ty.clone(), "yes_capture"),
            function("stdlib.numeric.+"),
            value(ty.clone(), "no_capture"),
            function("stdlib.numeric.-"),
            Value::erased(node("1", vec![])),
        ];
        if op == "core.if_guardedc" {
            args.push(Value::erased(proof()));
        }
        let result = l.lower_operation(op, args, &[ty]).unwrap();
        assert_eq!(result.len(), 1);
        let Instruction::If { yes, no, .. } = l.body.last().unwrap() else {
            panic!("expected conditional")
        };
        assert!(yes.iter().any(|i| matches!(i, Instruction::Let(_, expression) if expression.contains("yes_capture + context"))));
        assert!(no.iter().any(|i| matches!(i, Instruction::Let(_, expression) if expression.contains("no_capture - context"))));
    }
}

#[test]
fn callback_primitives_reject_missing_and_extra_ports() {
    for (op, arity) in [
        ("core.ifc", 7),
        ("core.if_guardedc", 8),
        ("core.fold.boundedc", 5),
        ("core.fold.bounded_u64c", 5),
        ("core.fold.tracec", 6),
        ("core.fold.trace_u64c", 6),
        ("unsafe.launchc", 3),
        ("unsafe.launch_sharedc", 4),
    ] {
        for count in [arity - 1, arity + 1] {
            let templates = BTreeMap::new();
            let mut l = lowerer(&templates);
            let args = vec![Value::erased(node("1", vec![])); count];
            assert!(
                matches!(l.lower_operation(op, args, &[]), Err(CodegenError::Invalid { reason, .. }) if reason.contains("operands")),
                "{op}: {count}"
            );
            assert!(l.body.is_empty());
        }
    }
}

#[test]
fn callback_binding_preserves_erased_captures_and_rejects_dynamic_functions() {
    let ty = scalar("u32");
    let environment_ty = node("*", vec![proof(), ty.clone()]);
    let environment = product(
        environment_ty.clone(),
        vec![Value::erased(proof()), value(ty.clone(), "capture")],
    );
    let mut function = Value {
        ty: node(
            "val",
            vec![node(
                "->",
                vec![node("*", vec![environment_ty, ty.clone()]), ty.clone()],
            )],
        ),
        repr: Repr::Function("test".parse().unwrap()),
    };
    let callback = Callback::new(&function, &environment).unwrap();
    assert_eq!(callback.captures.len(), 2);
    assert!(matches!(callback.captures[0].repr, Repr::Erased));
    assert_eq!(callback.parameters, vec![ty]);
    function.repr = Repr::Runtime("dynamic_function".into());
    assert!(Callback::new(&function, &environment).is_err());
}

#[test]
fn nvidia_bf16_fp8_and_wmma_specialize_independently_in_mixed_kernels() {
    let mma_inputs = vec![
        Variable {
            name: "a".into(),
            ty: CType::MmaBf16A,
        },
        Variable {
            name: "b".into(),
            ty: CType::MmaBf16B,
        },
        Variable {
            name: "c".into(),
            ty: CType::MmaF32Acc,
        },
    ];
    let mma = Instruction::NvidiaMma {
        result: Variable {
            name: "d".into(),
            ty: CType::MmaF32Acc,
        },
        a: mma_inputs[0].clone(),
        b: mma_inputs[1].clone(),
        accumulator: mma_inputs[2].clone(),
    };
    let wmma_inputs = vec![
        Variable {
            name: "wa".into(),
            ty: CType::WmmaBf16x16,
        },
        Variable {
            name: "wb".into(),
            ty: CType::WmmaBf16x16,
        },
        Variable {
            name: "wc".into(),
            ty: CType::WmmaF32x8,
        },
    ];
    let wmma = Instruction::WmmaMma {
        result: Variable {
            name: "wd".into(),
            ty: CType::WmmaF32x8,
        },
        a: wmma_inputs[0].clone(),
        b: wmma_inputs[1].clone(),
        accumulator: wmma_inputs[2].clone(),
    };
    let fp8_inputs = vec![
        Variable {
            name: "fa".into(),
            ty: CType::MmaFp8A,
        },
        Variable {
            name: "fb".into(),
            ty: CType::MmaFp8B,
        },
    ];
    let fp8 = Instruction::NvidiaMma {
        result: Variable {
            name: "fd".into(),
            ty: CType::MmaF32Acc,
        },
        a: fp8_inputs[0].clone(),
        b: fp8_inputs[1].clone(),
        accumulator: mma_inputs[2].clone(),
    };
    let nested = |body| Instruction::For {
        index: "i".into(),
        index_type: CType::U32,
        end: "2".into(),
        body: vec![Instruction::If {
            condition: "true".into(),
            yes: body,
            no: vec![],
        }],
    };
    let mut modules = Modules {
        bf16: true,
        wmma: true,
        nvidia_mma: true,
        fp8: true,
        nvidia_fp8_mma: true,
        ..Default::default()
    };
    modules.kernels.insert(
        "mma_only".into(),
        Function {
            symbol: "mma_only".into(),
            inputs: mma_inputs.clone(),
            outputs: vec![],
            body: vec![nested(vec![mma.clone()])],
        },
    );
    modules.kernels.insert(
        "mixed".into(),
        Function {
            symbol: "mixed".into(),
            inputs: mma_inputs
                .into_iter()
                .chain(wmma_inputs)
                .chain(fp8_inputs)
                .collect(),
            outputs: vec![],
            body: vec![nested(vec![wmma, mma, fp8])],
        },
    );
    modules.kernels.insert(
        "fragment_only".into(),
        Function {
            symbol: "fragment_only".into(),
            inputs: vec![],
            outputs: vec![],
            body: vec![Instruction::Let(
                Variable {
                    name: "z".into(),
                    ty: CType::MmaF32Acc,
                },
                "{}".into(),
            )],
        },
    );
    let launch = |name: &str| Instruction::Launch {
        kernel: name.into(),
        grid: "grid".into(),
        shared_bytes: "0".into(),
        arguments: match name {
            "mma_only" => vec!["a", "b", "c"],
            "mixed" => vec!["a", "b", "c", "wa", "wb", "wc", "fa", "fb"],
            _ => vec![],
        }
        .into_iter()
        .map(str::to_owned)
        .collect(),
    };
    modules.functions.insert(
        "host".into(),
        Function {
            symbol: "host".into(),
            inputs: vec![],
            outputs: vec![],
            body: vec![nested(vec![
                launch("mma_only"),
                launch("mixed"),
                launch("fragment_only"),
            ])],
        },
    );
    for dialect in [GpuDialect::Hip, GpuDialect::Cuda] {
        let source = render_runtime_module(&modules, dialect).unwrap().source;
        assert_eq!(
            source.matches("template<int CatenaMmaEmulate>\n").count(),
            1
        );
        assert_eq!(
            source
                .matches("template<bool CatenaWmmaEmulate, int CatenaMmaEmulate>\n")
                .count(),
            1
        );
        assert!(source.contains("catena_wmma_mma<CatenaWmmaEmulate>(wa,wb,wc)"));
        assert!(source.contains("catena_mma_bf16_f32<CatenaMmaEmulate>(a,b,c)"));
        assert!(source.contains("catena_mma_fp8_f32<CatenaMmaEmulate>(fa,fb,c)"));
        for mode in [0, 1, 2] {
            assert!(source.contains(&format!(
                "mma_only<{mode}><<<grid.blocks,grid.threads,0>>>(a, b, c)"
            )));
            for wmma in ["true", "false"] {
                assert!(source.contains(&format!(
                    "mixed<{wmma}, {mode}><<<grid.blocks,grid.threads,0>>>(a, b, c, wa, wb, wc, fa, fb)"
                )));
            }
        }
        assert!(source.contains("fragment_only<<<grid.blocks,grid.threads,0>>>()"));
        assert!(!source.contains("fragment_only<0>"));
        assert!(!source.contains("fragment_only<true"));
    }
}
