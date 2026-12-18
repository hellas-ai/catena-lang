//! Exercise the real compiled Lean core, including the C ownership boundary.
use catena_core::{
    Address, Configuration, CoreBackend, ExecutionOutcome, ExecutionStatus, Heap, Machine, Mem,
    MemorySpace, Program, ProgramUse, Value as Input,
};
use catena_core::{OutputData, OutputValue};
use catena_lean_core::LeanCore;
fn core() -> &'static LeanCore {
    static CORE: std::sync::OnceLock<LeanCore> = std::sync::OnceLock::new();
    CORE.get_or_init(|| LeanCore::bundled().unwrap())
}
use serde_json::{Value, json};
fn tag(k: &str, a: Value) -> Value {
    json!({"kind":k,"args":a})
}
fn u(n: u64) -> Value {
    tag("lit", tag("u64", json!(n.to_string())))
}
fn v(n: &str) -> Value {
    tag("var", json!(n))
}
fn seq(xs: Vec<Value>) -> Value {
    xs.into_iter()
        .rev()
        .fold(json!({"kind":"skip"}), |b, a| tag("seq", json!([a, b])))
}
fn load(core: &LeanCore, ast: &Value, name: &str) -> catena_core::Result<Program> {
    core.load_test_program(&serde_json::to_vec(
        &json!({"schema_version":1,"status":"decoded_program",
        "semantics_version":"catena-canonical-v1","declaration":name,"ast":ast}),
    )?)
}
fn program(body: Value) -> Box<dyn Machine> {
    let p = load(
        core(),
        &json!({"parameters":[],"outputs":[{"kind":"u64"}],"body":body}),
        "test",
    )
    .unwrap();
    core().machine(ProgramUse::AllowUnverified(&p)).unwrap()
}
fn finish(p: &dyn Machine, mut c: Configuration) -> ExecutionOutcome {
    for _ in 0..200 {
        let next = p.step(&c).unwrap();
        if next.steps == 0 {
            return next;
        }
        assert!(p.check_transition(&c, &next.configuration).unwrap());
        c = next.configuration;
    }
    panic!("machine did not finish");
}
#[test]
fn one_step_snapshots_and_program_binding() {
    let p = program(seq(vec![
        tag(
            "assign",
            json!(["x", tag("add", json!([u(u64::MAX), u(2)]))]),
        ),
        tag("ret", json!([v("x")])),
    ]));
    let initial = p.initialize(&[], &Heap::new()).unwrap();
    let bytes = initial.export().unwrap();
    let restored = p.restore(&bytes).unwrap();
    assert_eq!(initial.export().unwrap(), restored.export().unwrap());
    let first = p.step(&initial).unwrap();
    assert_eq!(first.steps, 1);
    assert_eq!(
        initial.export().unwrap(),
        bytes,
        "step must preserve its input"
    );
    let end = finish(p.as_ref(), first.configuration);
    assert_eq!(
        end.configuration.execution_status().unwrap(),
        ExecutionStatus::Halted
    );
    assert_eq!(
        end.configuration.returned_output().unwrap(),
        Some(OutputData(vec![OutputValue::Scalar(Input::U64(1))]))
    );
    let other = program(tag("ret", json!([])));
    assert!(other.restore(&bytes).is_err());
    assert!(other.step(&restored).is_err());
}
#[test]
fn faults_blocking_and_bad_inputs_are_distinct() {
    let p = program(tag("assign", json!(["x", tag("div", json!([u(1), u(0)]))])));
    let c = p.initialize(&[], &Heap::new()).unwrap();
    assert_eq!(
        finish(p.as_ref(), c)
            .configuration
            .execution_status()
            .unwrap(),
        ExecutionStatus::Faulted
    );
    let p = program(tag("barrier", json!("7")));
    let c = p.initialize(&[], &Heap::new()).unwrap();
    assert_eq!(
        p.step(&c)
            .unwrap()
            .configuration
            .execution_status()
            .unwrap(),
        ExecutionStatus::Blocked
    );
    assert!(p.initialize(&[Input::U64(0)], &Heap::new()).is_err());
    assert!(p.restore(b"{}").is_err());
}
#[test]
fn launches_release_barriers_and_restore_host_state() {
    let p = program(seq(vec![
        tag("call", json!([["g"], "grid.make", [u(2), u(2)]])),
        tag("assign", json!(["x", u(9)])),
        tag(
            "parallelFor",
            json!([
                "g",
                seq(vec![
                    tag(
                        "assign",
                        json!(["x", tag("thread", json!({"kind":"threadId"}))])
                    ),
                    tag("barrier", json!("3"))
                ]),
                []
            ]),
        ),
        tag("ret", json!([v("x")])),
    ]));
    let c = p.initialize(&[], &Heap::new()).unwrap();
    let end = finish(p.as_ref(), c);
    assert_eq!(
        end.configuration.execution_status().unwrap(),
        ExecutionStatus::Halted
    );
    assert_eq!(
        end.configuration.returned_output().unwrap(),
        Some(OutputData(vec![OutputValue::Scalar(Input::U64(9))]))
    );
    let p = program(seq(vec![
        tag("call", json!([["g"], "grid.make", [u(1), u(2)]])),
        tag(
            "parallelFor",
            json!([
                "g",
                tag(
                    "ifThenElse",
                    json!([
                        tag(
                            "eq",
                            json!([tag("thread", json!({"kind":"threadId"})), u(0)])
                        ),
                        tag("barrier", json!("1")),
                        tag("barrier", json!("2"))
                    ])
                ),
                []
            ]),
        ),
    ]));
    let c = p.initialize(&[], &Heap::new()).unwrap();
    assert_eq!(
        finish(p.as_ref(), c)
            .configuration
            .execution_status()
            .unwrap(),
        ExecutionStatus::Blocked
    );
}
#[test]
fn heap_ownership_shared_allocation_and_byte_access() {
    let location = |n: &str, i: Value| json!({"memory":n,"index":i});
    let core = core();
    let p=load(&core, &json!({"parameters":[{"name":"out","value_type":{"kind":"mem"}}],"body":seq(vec![
        tag("call",json!([["g"],"grid.make",[u(1),u(2)]])),
        tag("parallelFor",json!(["g",seq(vec![
            tag("write",json!([location("tile",u(0)),tag("lit",tag("u8",json!("42")))])),
            tag("barrier",json!("0")),
            tag("read",json!(["x",location("tile",u(0))])),
            tag("write",json!([location("out",tag("thread",json!({"kind":"threadId"}))),v("x")]))]),[{"name":"tile","size":u(1)}]])),tag("ret",json!([]))])}),"memory").unwrap();
    let p = core.machine(ProgramUse::AllowUnverified(&p)).unwrap();
    let inputs = vec![Input::Mem(Mem {
        memory: "allocation".into(),
        byte_length: 2.into(),
    })];
    let address = |index| Address {
        space: MemorySpace::Global,
        memory: "allocation".into(),
        index,
        block: 0.into(),
    };
    let heap = Heap::from([(address(0), 0), (address(1), 0)]);
    assert!(p.initialize(&inputs, &Heap::new()).is_err());
    let c = p.initialize(&inputs, &heap).unwrap();
    let end = finish(p.as_ref(), c);
    let s: Value = serde_json::from_slice(&end.configuration.export().unwrap()).unwrap();
    assert_eq!(
        s["machine"]["configuration"]["heap"]
            .as_object()
            .unwrap()
            .values()
            .collect::<Vec<_>>(),
        vec![&json!("42"), &json!("42")]
    );
}
#[test]
fn wire_validation_and_runtime_ownership_across_callers() {
    let core = core();
    for body in [
        json!({"kind":"skip","extra":true}),
        tag("unknown", json!([])),
        tag("ret", json!([tag("lit", tag("u8", json!("256")))])),
        tag("call", json!([["x"], "arbitrary.external", []])),
    ] {
        assert!(load(&core, &json!({"parameters":[],"body":body}), "invalid").is_err());
    }
    let joins: Vec<_> = (0..4)
        .map(|_| {
            std::thread::spawn(|| {
                for _ in 0..20 {
                    let p = program(tag("ret", json!([u(7)])));
                    let c = p.initialize(&[], &Heap::new()).unwrap();
                    assert_eq!(
                        finish(p.as_ref(), c)
                            .configuration
                            .execution_status()
                            .unwrap(),
                        ExecutionStatus::Halted
                    );
                }
            })
        })
        .collect();
    for j in joins {
        j.join().unwrap();
    }
}

#[test]
fn external_fault_has_an_explicit_call_frame_transition() {
    let p = program(tag("call", json!([["g"], "grid.make", [u(0), u(2)]])));
    let initial = p.initialize(&[], &Heap::new()).unwrap();
    let invoke = p.step(&initial).unwrap();
    let failed = p.step(&invoke.configuration).unwrap();
    assert_eq!(failed.steps, 1);
    let state: Value = serde_json::from_slice(&failed.configuration.export().unwrap()).unwrap();
    assert_eq!(
        state["machine"]["configuration"]["control"]["kind"],
        "callFault"
    );
    let abort = p.step(&failed.configuration).unwrap();
    assert_eq!(abort.steps, 1);
    assert_eq!(
        p.step(&abort.configuration)
            .unwrap()
            .configuration
            .execution_status()
            .unwrap(),
        ExecutionStatus::Faulted
    );
    assert!(p.restore(&[0xff]).is_err());
}

#[test]
fn residual_steps_and_semantics_version_are_bound() {
    let p = program(tag(
        "seq",
        json!([
            tag("assign", json!(["x", u(7)])),
            tag("ret", json!([v("x")]))
        ]),
    ));
    let initial = p.initialize(&[], &Heap::new()).unwrap();
    let mut snapshot: Value = serde_json::from_slice(&initial.export().unwrap()).unwrap();
    assert_eq!(
        snapshot["machine"]["semantics_version"],
        "catena-canonical-v1"
    );
    snapshot["machine"]["semantics_version"] = json!("unsupported");
    assert!(p.restore(&serde_json::to_vec(&snapshot).unwrap()).is_err());

    let entered = p.step(&initial).unwrap();
    let state: Value = serde_json::from_slice(&entered.configuration.export().unwrap()).unwrap();
    assert_eq!(
        state["machine"]["configuration"]["control"]["kind"],
        "sequence"
    );
    assert_eq!(
        state["machine"]["configuration"]["control"]["args"][0]["args"][0]["kind"],
        "assign"
    );
    let assigned = p.step(&entered.configuration).unwrap();
    let state: Value = serde_json::from_slice(&assigned.configuration.export().unwrap()).unwrap();
    assert_eq!(
        state["machine"]["configuration"]["control"]["args"][0]["kind"],
        "done"
    );
    let continued = p.step(&assigned.configuration).unwrap();
    let returned = p.step(&continued.configuration).unwrap();
    assert_eq!(
        p.step(&returned.configuration)
            .unwrap()
            .configuration
            .execution_status()
            .unwrap(),
        ExecutionStatus::Halted
    );
    assert_eq!(
        returned.configuration.returned_output().unwrap(),
        Some(OutputData(vec![OutputValue::Scalar(Input::U64(7))]))
    );

    let p = program(json!({"kind":"skip"}));
    let initial = p.initialize(&[], &Heap::new()).unwrap();
    let completed = p.step(&initial).unwrap();
    assert_eq!(completed.steps, 1);
    let terminal = p.step(&completed.configuration).unwrap();
    assert_eq!(
        terminal.configuration.execution_status().unwrap(),
        ExecutionStatus::Halted
    );
    assert_eq!(
        terminal.configuration.export().unwrap(),
        completed.configuration.export().unwrap()
    );
}

#[test]
fn memory_descriptor_is_a_local_value_with_an_extent() {
    let core = core();
    let p = load(
        &core,
        &json!({
            "parameters":[{"name":"m","value_type":{"kind":"mem"}}],
            "outputs":[{"kind":"mem"},{"kind":"u64"}],
            "body":tag("ret", json!([v("m"), tag("memSize", v("m"))]))
        }),
        "descriptor",
    )
    .unwrap();
    let machine = core.machine(ProgramUse::AllowUnverified(&p)).unwrap();
    let descriptor = Input::Mem(Mem {
        memory: "allocation".into(),
        byte_length: 0.into(),
    });
    let initial = machine
        .initialize(&[descriptor.clone()], &Heap::new())
        .unwrap();
    let end = finish(machine.as_ref(), initial);
    let snapshot: Value = serde_json::from_slice(&end.configuration.export().unwrap()).unwrap();
    assert_eq!(
        snapshot["machine"]["configuration"]["control"]["args"][0],
        serde_json::to_value(&descriptor).unwrap()
    );
    assert_eq!(
        end.configuration.returned_output().unwrap(),
        Some(OutputData(vec![
            OutputValue::Buffer(vec![]),
            OutputValue::Scalar(Input::U64(0))
        ]))
    );
    assert!(serde_json::from_value::<Input>(json!({"kind":"mem","args":"allocation"})).is_err());
    assert!(
        load(
            &core,
            &json!({
                "parameters":[{"name":"m","value_type":{"kind":"buffer"}}],
                "body":tag("ret", json!([]))
            }),
            "legacy"
        )
        .is_err()
    );
}
