//! Backend-owned objects, full execution, and local snapshot inspection.
use catena_core::ProgramUse;
use catena_core::{
    CoreBackend, ExecutionStatus, Heap, Node, Program, ProgramData, Structure, Value,
};
use catena_core::{OutputData, OutputValue};
use catena_lean_core::LeanCore;
use serde_json::{Value as JsonValue, json};

fn content(parameters: JsonValue, body: JsonValue) -> Vec<u8> {
    serde_json::to_vec(&json!({"schema_version":1,"semantics_version":"catena-canonical-v1",
        "status":"decoded_program","declaration":"opaque","ast":{"parameters":parameters,"body":body}})).unwrap()
}
fn content_with_outputs(parameters: JsonValue, body: JsonValue, outputs: JsonValue) -> Vec<u8> {
    let mut program: JsonValue = serde_json::from_slice(&content(parameters, body)).unwrap();
    program["ast"]["outputs"] = outputs;
    serde_json::to_vec(&program).unwrap()
}
fn materialize(s: &Structure) -> JsonValue {
    match s.node().unwrap() {
        Node::Scalar(value) => serde_json::to_value(value).unwrap(),
        Node::Object(fields) => JsonValue::Object(
            fields
                .into_iter()
                .map(|(k, v)| (k, materialize(&v)))
                .collect(),
        ),
        Node::Sequence(children) => JsonValue::Array(children.iter().map(materialize).collect()),
    }
}
#[test]
fn full_execution_preserves_public_abi_values() {
    let core = LeanCore::bundled().unwrap();
    let cases = [
        ("bool", "", Value::Bool(true)),
        ("u16", "", Value::U16(u16::MAX)),
        ("u32", "", Value::U32(u32::MAX)),
        ("u64", "", Value::U64(u64::MAX)),
        ("f32", "", Value::F32(0x80000000)),
        ("f32", "", Value::F32(0x7fc00001)),
    ];
    for (kind, _bits, value) in cases {
        let bytes = content_with_outputs(
            json!([{"name":"x","value_type":{"kind":kind}}]),
            json!({"kind":"ret","args":[{"kind":"var","args":"x"}]}),
            json!([{"kind":kind}]),
        );
        let p = core.load_test_program(&bytes).unwrap();
        let c = core
            .machine(ProgramUse::AllowUnverified(&p))
            .unwrap()
            .initialize(&[value.clone()], &Heap::new())
            .unwrap();
        let original = c.export().unwrap();
        let next = core
            .machine(ProgramUse::AllowUnverified(&p))
            .unwrap()
            .step(&c)
            .unwrap();
        assert_eq!(c.export().unwrap(), original);
        assert_eq!(next.steps, 1);
        assert_eq!(
            next.configuration.returned_output().unwrap(),
            Some(OutputData(vec![OutputValue::Scalar(value)]))
        );
        let observed = core
            .machine(ProgramUse::AllowUnverified(&p))
            .unwrap()
            .step(&next.configuration)
            .unwrap();
        assert_eq!(
            observed.configuration.execution_status().unwrap(),
            ExecutionStatus::Halted
        );
        assert_eq!(observed.steps, 0);
        assert_eq!(
            observed.configuration.export().unwrap(),
            next.configuration.export().unwrap()
        );
        // The structural view and exported snapshot describe the same state.
        assert_eq!(
            materialize(&next.configuration.canonical_structure().unwrap()),
            serde_json::from_slice::<JsonValue>(&next.configuration.export().unwrap()).unwrap()
        );
    }
}

#[test]
fn restore_rejects_wrong_bindings_programs_and_thread_indices() {
    let core = LeanCore::bundled().unwrap();
    let p = core
        .load_test_program(&content(json!([]), json!({"kind":"skip"})))
        .unwrap();
    let c = core
        .machine(ProgramUse::AllowUnverified(&p))
        .unwrap()
        .initialize(&[], &Heap::new())
        .unwrap();
    let original: JsonValue = serde_json::from_slice(&c.export().unwrap()).unwrap();
    for path in [
        vec!["core_build"],
        vec!["execution_profile", "scheduler"],
        vec!["machine", "program"],
        vec!["machine", "semantics_version"],
    ] {
        let mut modified = original.clone();
        let mut field = &mut modified;
        for key in path {
            field = &mut field[key];
        }
        *field = json!("incompatible");
        assert!(
            core.machine(ProgramUse::AllowUnverified(&p))
                .unwrap()
                .restore(&serde_json::to_vec(&modified).unwrap())
                .is_err()
        );
    }
    let other = core
        .load_test_program(&content(json!([]), json!({"kind":"ret","args":[]})))
        .unwrap();
    assert!(
        core.machine(ProgramUse::AllowUnverified(&other))
            .unwrap()
            .step(&c)
            .is_err()
    );
    let mut invalid = original;
    invalid["machine"]["configuration"]["control"]["args"][1]["context"] = json!([
        {"block_count":"1","threads_per_block":"1"}, "1", "0"
    ]);
    assert!(
        core.machine(ProgramUse::AllowUnverified(&p))
            .unwrap()
            .restore(&serde_json::to_vec(&invalid).unwrap())
            .is_err()
    );
    assert_eq!(
        core.machine(ProgramUse::AllowUnverified(&p))
            .unwrap()
            .advance(&c, 0)
            .unwrap()
            .configuration
            .export()
            .unwrap(),
        c.export().unwrap()
    );
}

#[test]
fn batched_execution_matches_repeated_steps_and_views_keep_values_alive() {
    let core = LeanCore::bundled().unwrap();
    let p = core
        .load_test_program(include_bytes!("fixtures/increment.json"))
        .unwrap();
    let initial = core
        .machine(ProgramUse::AllowUnverified(&p))
        .unwrap()
        .initialize(&[Value::U64(10)], &Heap::new())
        .unwrap();
    let batch = core
        .machine(ProgramUse::AllowUnverified(&p))
        .unwrap()
        .advance(&initial, 20)
        .unwrap();
    let mut c = initial;
    for _ in 0..batch.steps {
        c = core
            .machine(ProgramUse::AllowUnverified(&p))
            .unwrap()
            .step(&c)
            .unwrap()
            .configuration;
    }
    assert_eq!(c.export().unwrap(), batch.configuration.export().unwrap());
    assert_eq!(
        batch.configuration.execution_status().unwrap(),
        ExecutionStatus::Halted
    );
    assert_eq!(batch.steps, 4);
    assert_eq!(
        batch.configuration.returned_output().unwrap(),
        Some(OutputData(vec![OutputValue::Scalar(Value::U64(11))]))
    );
    let exported: JsonValue = serde_json::from_slice(&c.export().unwrap()).unwrap();
    let view = c.canonical_structure().unwrap();
    drop(c);
    drop(batch);
    drop(p);
    drop(core);
    // The view and its children own their snapshot data independently.
    let view = match view.node().unwrap() {
        Node::Object(fields) => fields,
        _ => panic!("expected root object"),
    };
    let actual: serde_json::Map<String, JsonValue> = view
        .into_iter()
        .map(|(k, v)| (k, materialize(&v)))
        .collect();
    assert_eq!(JsonValue::Object(actual), exported);
}

#[test]
fn foreign_backend_objects_fail_safely_and_program_clones_share_ownership() {
    struct Foreign;
    impl ProgramData for Foreign {
        fn name(&self) -> &str {
            "foreign"
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn export(&self) -> catena_core::Result<Vec<u8>> {
            Ok(b"{}".to_vec())
        }
        fn validate_output_shape(&self, _: &catena_core::OutputData) -> catena_core::Result<()> {
            Err("foreign program has no ABI".into())
        }
    }
    let core = LeanCore::bundled().unwrap();
    assert!(
        core.machine(ProgramUse::AllowUnverified(&Program::new(Foreign)))
            .is_err()
    );
    let p = core
        .load_test_program(&content(json!([]), json!({"kind":"skip"})))
        .unwrap();
    let exported = p.export().unwrap();
    let cloned = p.clone();
    drop(p);
    let c = core
        .machine(ProgramUse::AllowUnverified(&cloned))
        .unwrap()
        .initialize(&[], &Heap::new())
        .unwrap();
    let restored_program = core.load_test_program(&exported).unwrap();
    let restored = core
        .machine(ProgramUse::AllowUnverified(&restored_program))
        .unwrap()
        .restore(&c.export().unwrap())
        .unwrap();
    assert_eq!(
        core.machine(ProgramUse::AllowUnverified(&restored_program))
            .unwrap()
            .step(&restored)
            .unwrap()
            .steps,
        1
    );
}

#[test]
fn bound_machine_replays_and_checks_only_single_transitions() {
    let core = LeanCore::bundled().unwrap();
    let p = core
        .load_test_program(include_bytes!("fixtures/increment.json"))
        .unwrap();
    let exported = p.export().unwrap();
    let machine = core.machine(ProgramUse::AllowUnverified(&p)).unwrap();
    drop(p); // The machine owns its program binding, independently of this handle.
    assert_eq!(machine.program().export().unwrap(), exported);
    let initial = machine.initialize(&[Value::U64(10)], &Heap::new()).unwrap();
    let first = machine.step(&initial).unwrap();
    let replay = machine.step(&initial).unwrap();
    assert_eq!(first.steps, 1);
    assert_eq!(
        first.configuration.export().unwrap(),
        replay.configuration.export().unwrap()
    );
    assert!(
        machine
            .check_transition(&initial, &first.configuration)
            .unwrap()
    );
    assert!(!machine.check_transition(&initial, &initial).unwrap());
    let finished = machine.advance(&initial, 20).unwrap();
    assert!(
        !machine
            .check_transition(&initial, &finished.configuration)
            .unwrap()
    );
    assert!(
        !machine
            .check_transition(&finished.configuration, &finished.configuration)
            .unwrap()
    );
    let restored = machine
        .restore(&first.configuration.export().unwrap())
        .unwrap();
    assert!(machine.check_transition(&initial, &restored).unwrap());

    let other = core
        .load_test_program(&content(json!([]), json!({"kind":"skip"})))
        .unwrap();
    let other_machine = core.machine(ProgramUse::AllowUnverified(&other)).unwrap();
    let foreign = other_machine.initialize(&[], &Heap::new()).unwrap();
    assert!(machine.check_transition(&initial, &foreign).is_err());
    assert!(
        machine
            .check_transition(&foreign, &first.configuration)
            .is_err()
    );
    assert!(machine.step(&foreign).is_err());
    assert!(!other_machine.check_transition(&foreign, &foreign).unwrap());
}

#[test]
fn transition_validation_ignores_map_order_after_restore() {
    let core = LeanCore::bundled().unwrap();
    let p = core
        .load_test_program(&content(
            json!([
                {"name":"z","value_type":{"kind":"u64"}},
                {"name":"a","value_type":{"kind":"u64"}}
            ]),
            json!({"kind":"skip"}),
        ))
        .unwrap();
    let machine = core.machine(ProgramUse::AllowUnverified(&p)).unwrap();
    let before = machine
        .initialize(&[Value::U64(9), Value::U64(2)], &Heap::new())
        .unwrap();
    let after = machine.step(&before).unwrap().configuration;
    // Native parameter order is z,a; JSON object restoration orders it a,z.
    let restored = machine.restore(&after.export().unwrap()).unwrap();
    assert!(machine.check_transition(&before, &restored).unwrap());

    let mut changed: JsonValue = serde_json::from_slice(&after.export().unwrap()).unwrap();
    changed["machine"]["configuration"]["control"]["args"]["store"]["z"] =
        json!({"kind":"u64","args":"10"});
    let changed = machine
        .restore(&serde_json::to_vec(&changed).unwrap())
        .unwrap();
    assert!(!machine.check_transition(&before, &changed).unwrap());
}

#[test]
fn internal_types_are_not_abi_arguments() {
    let core = LeanCore::bundled().unwrap();
    for (kind, value) in [
        (
            "grid",
            Value::Grid(catena_core::Grid {
                block_count: 1.into(),
                threads_per_block: 1.into(),
            }),
        ),
        ("shared", Value::Shared("tile".into())),
    ] {
        let p = core
            .load_test_program(&content(
                json!([{"name":"x","value_type":{"kind":kind}}]),
                json!({"kind":"ret","args":[]}),
            ))
            .unwrap();
        assert!(
            core.machine(ProgramUse::AllowUnverified(&p))
                .unwrap()
                .initialize(&[value], &Heap::new())
                .is_err(),
            "{kind}"
        );
    }
}

#[test]
fn byte_and_bf16_values_are_available_to_reference_execution() {
    let core = LeanCore::bundled().unwrap();
    let p = core
        .load_test_program(&content_with_outputs(
            json!([]),
            json!({"kind":"ret","args":[
                {"kind":"lit","args":{"kind":"u8","args":"255"}},
                {"kind":"lit","args":{"kind":"bf16","args":"32705"}}
            ]}),
            json!([{"kind":"u8"},{"kind":"bf16"}]),
        ))
        .unwrap();
    let machine = core.machine(ProgramUse::AllowUnverified(&p)).unwrap();
    let initial = machine.initialize(&[], &Heap::new()).unwrap();
    let result = machine.step(&initial).unwrap();
    assert_eq!(
        result.configuration.returned_output().unwrap(),
        Some(OutputData(vec![
            OutputValue::Scalar(Value::U8(255)),
            OutputValue::Scalar(Value::Bf16(0x7fc1))
        ]))
    );
}

#[test]
fn executable_naturals_are_rejected() {
    let core = LeanCore::bundled().unwrap();
    assert!(
        core.load_test_program(&content(
            json!([{"name":"x","value_type":{"kind":"nat"}}]),
            json!({"kind":"skip"})
        ))
        .is_err()
    );
    for expression in [
        json!({"kind":"lit","args":{"kind":"nat","args":"1"}}),
        json!({"kind":"toNat","args":{"kind":"lit","args":{"kind":"u64","args":"1"}}}),
    ] {
        assert!(
            core.load_test_program(&content(
                json!([]),
                json!({"kind":"ret","args":[expression]})
            ))
            .is_err()
        );
    }
    assert!(serde_json::from_value::<Value>(json!({"kind":"nat","args":"1"})).is_err());
}

#[test]
fn configurations_are_bound_to_the_output_signature() {
    let core = LeanCore::bundled().unwrap();
    let mut json: JsonValue =
        serde_json::from_slice(&content(json!([]), json!({"kind":"skip"}))).unwrap();
    json["ast"]["outputs"] = json!([]);
    let p = core
        .load_test_program(&serde_json::to_vec(&json).unwrap())
        .unwrap();
    let machine = core.machine(ProgramUse::AllowUnverified(&p)).unwrap();
    let state = machine.initialize(&[], &Heap::new()).unwrap();
    json["ast"]["outputs"] = json!([{"kind":"u64"}]);
    let other = core
        .load_test_program(&serde_json::to_vec(&json).unwrap())
        .unwrap();
    let other = core.machine(ProgramUse::AllowUnverified(&other)).unwrap();
    assert!(other.step(&state).is_err());
    assert!(other.restore(&state.export().unwrap()).is_err());
}

#[test]
fn byte_and_bf16_abi_arguments_initialize_and_return() {
    let core = LeanCore::bundled().unwrap();
    let p = core.load_test_program(&content_with_outputs(
        json!([{"name":"byte","value_type":{"kind":"u8"}}, {"name":"bf","value_type":{"kind":"bf16"}}]),
        json!({"kind":"ret","args":[{"kind":"var","args":"byte"},{"kind":"var","args":"bf"}]}),
        json!([{"kind":"u8"},{"kind":"bf16"}]),
    )).unwrap();
    let machine = core.machine(ProgramUse::AllowUnverified(&p)).unwrap();
    let values = [Value::U8(255), Value::Bf16(0x7fc1)];
    let initial = machine.initialize(&values, &Heap::new()).unwrap();
    assert_eq!(
        machine
            .step(&initial)
            .unwrap()
            .configuration
            .returned_output()
            .unwrap(),
        Some(OutputData(
            values.into_iter().map(OutputValue::Scalar).collect()
        ))
    );
}

#[test]
fn configuration_inspection_and_program_output_validation() {
    use catena_core::{Address, ExecutionStatus, Mem, MemorySpace, OutputData, OutputValue};
    let core = LeanCore::bundled().unwrap();
    let mut bytes: JsonValue = serde_json::from_slice(&content(
        json!([{"name":"z","value_type":{"kind":"mem"}}, {"name":"a","value_type":{"kind":"f32"}}]),
        json!({"kind":"ret","args":[{"kind":"var","args":"a"},{"kind":"var","args":"z"}]}),
    ))
    .unwrap();
    bytes["ast"]["outputs"] = json!([{"kind":"f32"},{"kind":"mem"}]);
    let program = core
        .load_test_program(&serde_json::to_vec(&bytes).unwrap())
        .unwrap();
    let machine = core.machine(ProgramUse::AllowUnverified(&program)).unwrap();
    let values = [
        Value::Mem(Mem {
            memory: "allocation".into(),
            byte_length: 2.into(),
        }),
        Value::F32(0x7fc00001),
    ];
    let heap: Heap = [9, 255]
        .into_iter()
        .enumerate()
        .map(|(i, b)| {
            (
                Address {
                    space: MemorySpace::Global,
                    memory: "allocation".into(),
                    index: i as u64,
                    block: 0.into(),
                },
                b,
            )
        })
        .collect();
    let state = machine.initialize(&values, &heap).unwrap();
    assert_eq!(state.execution_status().unwrap(), ExecutionStatus::Running);
    let restored = machine.restore(&state.export().unwrap()).unwrap();
    assert_eq!(
        materialize(&state.canonical_structure().unwrap()),
        materialize(&restored.canonical_structure().unwrap())
    );
    assert_eq!(state.returned_output().unwrap(), None);
    let end = machine.step(&state).unwrap().configuration;
    assert_eq!(end.execution_status().unwrap(), ExecutionStatus::Halted);
    let output = OutputData(vec![
        OutputValue::Scalar(Value::F32(0x7fc00001)),
        OutputValue::Buffer(vec![9, 255]),
    ]);
    assert_eq!(end.returned_output().unwrap(), Some(output.clone()));
    program.validate_output_shape(&output).unwrap();
    assert!(program.validate_output_shape(&OutputData(vec![])).is_err());
    assert!(
        program
            .validate_output_shape(&OutputData(vec![
                OutputValue::Scalar(Value::F32(0)),
                OutputValue::Scalar(values[0].clone())
            ]))
            .is_err()
    );
    let mut incomplete = heap;
    incomplete.pop_first();
    assert!(machine.initialize(&values, &incomplete).is_err());
    let canonical = materialize(&end.canonical_structure().unwrap());
    drop(machine);
    drop(core);
    program.validate_output_shape(&output).unwrap();
    drop(program);
    assert_eq!(end.execution_status().unwrap(), ExecutionStatus::Halted);
    assert_eq!(end.returned_output().unwrap(), Some(output));
    assert_eq!(materialize(&end.canonical_structure().unwrap()), canonical);
}

#[test]
fn configuration_inspection_distinguishes_blocked_and_faulted() {
    use catena_core::ExecutionStatus;
    let core = LeanCore::bundled().unwrap();
    let p = core
        .load_test_program(&content(json!([]), json!({"kind":"skip"})))
        .unwrap();
    let machine = core.machine(ProgramUse::AllowUnverified(&p)).unwrap();
    let state = machine.initialize(&[], &Heap::new()).unwrap();
    let mut snapshot: JsonValue = serde_json::from_slice(&state.export().unwrap()).unwrap();
    snapshot["machine"]["configuration"]["control"] = json!({"kind":"abort"});
    let fault = machine
        .restore(&serde_json::to_vec(&snapshot).unwrap())
        .unwrap();
    assert_eq!(fault.execution_status().unwrap(), ExecutionStatus::Faulted);
    assert_eq!(fault.returned_output().unwrap(), None);
    let mut snapshot: JsonValue = serde_json::from_slice(&state.export().unwrap()).unwrap();
    snapshot["machine"]["configuration"]["control"]["args"][0] =
        json!({"kind":"barrier","args":"0"});
    let blocked = machine
        .restore(&serde_json::to_vec(&snapshot).unwrap())
        .unwrap();
    assert_eq!(
        blocked.execution_status().unwrap(),
        ExecutionStatus::Blocked
    );
    assert_eq!(blocked.returned_output().unwrap(), None);
}

#[test]
fn returned_output_distinguishes_no_return_empty_return_and_invalid_return() {
    use catena_core::{ExecutionStatus, OutputData};
    let core = LeanCore::bundled().unwrap();
    for (body, outputs, expected) in [
        (json!({"kind":"skip"}), json!([]), Ok(None)),
        (
            json!({"kind":"ret","args":[]}),
            json!([]),
            Ok(Some(OutputData(vec![]))),
        ),
        (
            json!({"kind":"ret","args":[]}),
            json!([{"kind":"u64"}]),
            Err(()),
        ),
    ] {
        let mut bytes: JsonValue = serde_json::from_slice(&content(json!([]), body)).unwrap();
        bytes["ast"]["outputs"] = outputs;
        let program = core
            .load_test_program(&serde_json::to_vec(&bytes).unwrap())
            .unwrap();
        let machine = core.machine(ProgramUse::AllowUnverified(&program)).unwrap();
        let initial = machine.initialize(&[], &Heap::new()).unwrap();
        let end = machine.advance(&initial, 10).unwrap().configuration;
        assert_eq!(end.execution_status().unwrap(), ExecutionStatus::Halted);
        assert_eq!(end.returned_output().map_err(|_| ()), expected);
    }
}

#[test]
fn restore_rejects_duplicate_logical_heap_addresses() {
    let core = LeanCore::bundled().unwrap();
    let p = core
        .load_test_program(&content(json!([]), json!({"kind":"skip"})))
        .unwrap();
    let machine = core.machine(ProgramUse::AllowUnverified(&p)).unwrap();
    let state = machine.initialize(&[], &Heap::new()).unwrap();
    let mut snapshot: JsonValue = serde_json::from_slice(&state.export().unwrap()).unwrap();
    // Distinct JSON object keys decode to the same semantic address.
    let first = r#"{"space":"global","memory":"m","index":"0","block":"0"}"#;
    let second = r#"{ "space":"global","memory":"m","index":"0","block":"0" }"#;
    snapshot["machine"]["configuration"]["heap"] = json!({first:"1", second:"2"});
    let error = machine
        .restore(&serde_json::to_vec(&snapshot).unwrap())
        .unwrap_err();
    assert!(error.to_string().contains("duplicate heap address"));
}

#[test]
fn execution_counts_and_configuration_status_have_separate_meanings() {
    let core = LeanCore::bundled().unwrap();
    let p = core
        .load_test_program(include_bytes!("fixtures/increment.json"))
        .unwrap();
    let machine = core.machine(ProgramUse::AllowUnverified(&p)).unwrap();
    let initial = machine.initialize(&[Value::U64(3)], &Heap::new()).unwrap();
    for (budget, steps, status) in [
        (0, 0, ExecutionStatus::Running),
        (3, 3, ExecutionStatus::Running),
        (4, 4, ExecutionStatus::Halted),
        (8, 4, ExecutionStatus::Halted),
    ] {
        let outcome = machine.advance(&initial, budget).unwrap();
        assert_eq!(outcome.steps, steps);
        assert_eq!(outcome.configuration.execution_status().unwrap(), status);
        let restored = machine
            .restore(&outcome.configuration.export().unwrap())
            .unwrap();
        assert_eq!(restored.execution_status().unwrap(), status);
        if steps == 0 {
            assert_eq!(
                outcome.configuration.export().unwrap(),
                initial.export().unwrap()
            );
        }
        if status == ExecutionStatus::Halted {
            let stopped = machine.step(&outcome.configuration).unwrap();
            assert_eq!(stopped.steps, 0);
            assert!(
                !machine
                    .check_transition(&outcome.configuration, &stopped.configuration)
                    .unwrap()
            );
        }
    }
    // A one-step budget can land directly in a blocked or faulted state. Neither
    // is a step limit or a successful return, even when the budget is exhausted.
    for (next_control, status) in [
        (
            json!({"kind":"barrier","args":"0"}),
            ExecutionStatus::Blocked,
        ),
        (
            json!({"kind":"assign","args":["x",{"kind":"div","args":[
                {"kind":"lit","args":{"kind":"u64","args":"1"}},
                {"kind":"lit","args":{"kind":"u64","args":"0"}}
            ]}]}),
            ExecutionStatus::Faulted,
        ),
    ] {
        let body = if status == ExecutionStatus::Blocked {
            json!({"kind":"seq","args":[{"kind":"skip"}, next_control]})
        } else {
            next_control
        };
        let p = core.load_test_program(&content(json!([]), body)).unwrap();
        let machine = core.machine(ProgramUse::AllowUnverified(&p)).unwrap();
        let initial = machine.initialize(&[], &Heap::new()).unwrap();
        let budget = if status == ExecutionStatus::Blocked {
            3
        } else {
            1
        };
        let outcome = machine.advance(&initial, budget).unwrap();
        assert_eq!(outcome.steps, budget);
        assert_eq!(outcome.configuration.execution_status().unwrap(), status);
        assert_eq!(outcome.configuration.returned_output().unwrap(), None);
        let stopped = machine.advance(&outcome.configuration, 10).unwrap();
        assert_eq!(stopped.steps, 0);
        assert_eq!(
            stopped.configuration.export().unwrap(),
            outcome.configuration.export().unwrap()
        );
        assert!(
            !machine
                .check_transition(&outcome.configuration, &stopped.configuration)
                .unwrap()
        );
    }
}
