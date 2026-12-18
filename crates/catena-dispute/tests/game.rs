//! Adversarial protocol tests execute real Lean transitions. Test-only program
//! loading bypasses certificate admission here; verification has separate tests.
use catena_core::{CoreBackend, Heap, OutputData, OutputValue, ProgramUse, Value, VerifiedProgram};
use catena_dispute::{
    arbiter::{self, Judge},
    protocol::*,
    *,
};
use catena_lean_core::LeanCore;
use ed25519_dalek::{Signer, SigningKey};
use serde_json::json;

fn fixture(core: &LeanCore) -> VerifiedProgram {
    let mut ast: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../catena-lean-core/tests/fixtures/increment.json"
    ))
    .unwrap();
    ast["ast"]["outputs"] = json!([{"kind":"u64"}]);
    let p = core
        .load_test_program(&serde_json::to_vec(&ast).unwrap())
        .unwrap();
    // Explicit fixture-only backend admission; no production API accepts raw code.
    VerifiedProgram::from_backend_verification(p, json!({"fixture":true}))
}
fn inputs() -> Inputs {
    Inputs {
        values: vec![Value::U64(3)],
        heap: Heap::new(),
    }
}
fn output(n: u64) -> OutputData {
    OutputData(vec![OutputValue::Scalar(Value::U64(n))])
}
fn setup(job: Job, output: Digest) -> (SignedAgreement, SignedResult) {
    let alice = SigningKey::from_bytes(&[1; 32]);
    let bob = SigningKey::from_bytes(&[2; 32]);
    let agreement = Agreement {
        domain: "test".into(),
        job,
        challenger: alice.verifying_key().to_bytes(),
        provider: bob.verifying_key().to_bytes(),
        opens_at: 10,
        expires_at: 100,
        response_window: 5,
    };
    let bytes = agreement.signing_bytes().unwrap();
    let result = SignedResult {
        output,
        signature: bob
            .sign(&SignedResult::signing_bytes(&agreement, output).unwrap())
            .to_bytes()
            .to_vec(),
    };
    (
        SignedAgreement {
            agreement,
            challenger_signature: alice.sign(&bytes).to_bytes().to_vec(),
            provider_signature: bob.sign(&bytes).to_bytes().to_vec(),
        },
        result,
    )
}
fn context(agreement: &Agreement, party: Party, height: u64) -> Context<'_> {
    Context {
        domain: &agreement.domain,
        height,
        sender: if party == Party::Challenger {
            agreement.challenger
        } else {
            agreement.provider
        },
    }
}
fn limits() -> AgreedLimits {
    AgreedLimits {
        max_ticks: 8,
        max_state_bytes: 1_000_000,
    }
}
fn open(judge: &Judge<'_, '_>, a: &SignedAgreement, result: &SignedResult) -> State {
    arbiter::apply(
        judge,
        context(&a.agreement, Party::Challenger, 10),
        None,
        Action::Open {
            agreement: Box::new(a.clone()),
            result: result.clone(),
        },
    )
    .unwrap()
}

#[test]
fn false_output_isolated_to_one_lean_transition() {
    let core = LeanCore::bundled().unwrap();
    let verified = fixture(&core);
    let program = Program::prepare(&core, &verified).unwrap();
    let job = program.job(Digest([3; 32]), &inputs(), limits()).unwrap();
    let claim = program.commit_output(&job, &output(6)).unwrap();
    let (a, result) = setup(job.clone(), claim);
    let judge = Judge::new(&program, &job, &inputs()).unwrap();
    let mut state = open(&judge, &a, &result);
    let machine = core.machine(ProgramUse::Verified(&verified)).unwrap();
    let mut session = program
        .session(&job, &inputs(), LocalLimits::default())
        .unwrap();
    // A dishonest provider can post a well-formed state with a fabricated return.
    let end = session.at(8).unwrap();
    let mut forged: serde_json::Value = serde_json::from_slice(&end.export().unwrap()).unwrap();
    forged["machine"]["configuration"]["control"]["args"][0]["args"] = json!("6");
    let forged = machine
        .restore(&serde_json::to_vec(&forged).unwrap())
        .unwrap();
    let wrong = program.state_commitment(&job, &forged).unwrap();
    state = arbiter::apply(
        &judge,
        context(&a.agreement, Party::Provider, 11),
        Some(&state),
        Action::ClaimTrace {
            previous: state.position(),
            ticks: 4,
            state: wrong,
            opening: forged.export().unwrap(),
        },
    )
    .unwrap();
    let mut height = 12;
    while let Stage::AwaitMidpoint(cursor) = state.stage().clone() {
        let midpoint = session.expand(&cursor).unwrap();
        state = arbiter::apply(
            &judge,
            context(&a.agreement, Party::Provider, height),
            Some(&state),
            Action::CommitMidpoint {
                previous: state.position(),
                midpoint: midpoint.clone(),
            },
        )
        .unwrap();
        height += 1;
        let half = session
            .choose(&cursor.children(&midpoint).unwrap())
            .unwrap();
        state = arbiter::apply(
            &judge,
            context(&a.agreement, Party::Challenger, height),
            Some(&state),
            Action::Choose {
                previous: state.position(),
                half,
            },
        )
        .unwrap();
        height += 1;
    }
    let Stage::AwaitStep(cursor) = state.stage() else {
        panic!("expected leaf")
    };
    assert_eq!((cursor.lo, cursor.hi), (3, 4));
    let before = session.open(cursor.lo, cursor.before).unwrap();
    state = arbiter::apply(
        &judge,
        context(&a.agreement, Party::Provider, height),
        Some(&state),
        Action::OpenStep {
            previous: state.position(),
            before,
            after: forged.export().unwrap(),
        },
    )
    .unwrap();
    assert_eq!(state.outcome(), Some(&Outcome::InvalidStep));
    let saved = State::from_trusted_bytes(&state.to_bytes().unwrap()).unwrap();
    assert_eq!(saved, state);
    assert!(
        arbiter::apply(
            &judge,
            context(&a.agreement, Party::Challenger, height),
            Some(&state),
            Action::Open {
                agreement: Box::new(a.clone()),
                result
            }
        )
        .is_err()
    );
}

#[test]
fn honest_helpers_do_not_advance_until_observed_and_find_no_disagreement() {
    let core = LeanCore::bundled().unwrap();
    let program = Program::prepare(&core, &fixture(&core)).unwrap();
    let job = program.job(Digest([4; 32]), &inputs(), limits()).unwrap();
    let (a, result) = setup(
        job.clone(),
        program.commit_output(&job, &output(4)).unwrap(),
    );
    let mut alice =
        challenger::Challenger::new(&program, &a.agreement, &inputs(), LocalLimits::default())
            .unwrap();
    let mut bob =
        provider::Provider::new(&program, &a.agreement, &inputs(), LocalLimits::default()).unwrap();
    let mut observe = |height, party, action: Action| {
        let action = Action::from_bytes(&action.to_bytes().unwrap()).unwrap();
        alice
            .observe(context(&a.agreement, party, height), action.clone())
            .unwrap();
        bob.observe(context(&a.agreement, party, height), action)
            .unwrap();
    };
    observe(
        10,
        Party::Challenger,
        Action::Open {
            agreement: Box::new(a.clone()),
            result,
        },
    );
    let old = bob.state().unwrap().clone();
    let claim = bob.commit().unwrap();
    assert_eq!(&old, bob.state().unwrap());
    alice
        .observe(context(&a.agreement, Party::Provider, 11), claim.clone())
        .unwrap();
    bob.observe(context(&a.agreement, Party::Provider, 11), claim)
        .unwrap();
    let midpoint = bob.commit().unwrap();
    alice
        .observe(context(&a.agreement, Party::Provider, 12), midpoint.clone())
        .unwrap();
    bob.observe(context(&a.agreement, Party::Provider, 12), midpoint)
        .unwrap();
    assert!(matches!(alice.next(), Err(Error::NoDisagreement)));
    let concede = Action::Concede {
        previous: alice.state().unwrap().position(),
    };
    alice
        .observe(context(&a.agreement, Party::Challenger, 13), concede)
        .unwrap();
    assert_eq!(
        alice.state().unwrap().outcome(),
        Some(&Outcome::Conceded(Party::Challenger))
    );
}

#[test]
fn endpoint_binding_signatures_replays_and_deadlines() {
    let core = LeanCore::bundled().unwrap();
    let program = Program::prepare(&core, &fixture(&core)).unwrap();
    let job = program.job(Digest([5; 32]), &inputs(), limits()).unwrap();
    let (a, result) = setup(
        job.clone(),
        program.commit_output(&job, &output(6)).unwrap(),
    );
    let judge = Judge::new(&program, &job, &inputs()).unwrap();
    let state = open(&judge, &a, &result);
    let mut corrupted = a.clone();
    corrupted.agreement.response_window += 1;
    assert!(corrupted.verify().is_err());
    let mut session = program
        .session(&job, &inputs(), LocalLimits::default())
        .unwrap();
    assert!(matches!(
        session.trace_claim(result.output),
        Err(Error::OutputMismatch)
    ));
    let end = session.at(8).unwrap();
    let endpoint = program.state_commitment(&job, &end).unwrap();
    let claim = Action::ClaimTrace {
        previous: state.position(),
        ticks: 8,
        state: endpoint,
        opening: end.export().unwrap(),
    };
    let resolved = arbiter::apply(
        &judge,
        context(&a.agreement, Party::Provider, 11),
        Some(&state),
        claim.clone(),
    )
    .unwrap();
    assert_eq!(resolved.outcome(), Some(&Outcome::InvalidEndpoint));
    assert!(
        arbiter::apply(
            &judge,
            context(&a.agreement, Party::Challenger, 11),
            Some(&state),
            claim.clone()
        )
        .is_err()
    );
    assert!(
        arbiter::apply(
            &judge,
            context(&a.agreement, Party::Provider, 15),
            Some(&state),
            claim
        )
        .is_err()
    );
    let timeout = Action::Timeout {
        previous: state.position(),
    };
    assert!(
        arbiter::apply(
            &judge,
            context(&a.agreement, Party::Challenger, 14),
            Some(&state),
            timeout.clone()
        )
        .is_err()
    );
    let expired = arbiter::apply(
        &judge,
        context(&a.agreement, Party::Challenger, 15),
        Some(&state),
        timeout,
    )
    .unwrap();
    assert_eq!(expired.outcome(), Some(&Outcome::Timeout(Party::Provider)));
    assert!(
        arbiter::apply(
            &judge,
            context(&a.agreement, Party::Provider, 11),
            Some(&state),
            Action::ClaimTrace {
                previous: Digest::default(),
                ticks: 8,
                state: endpoint,
                opening: vec![]
            }
        )
        .is_err()
    );
    assert_eq!(state.deadline(), 15);
}

#[test]
fn replay_budgets_and_job_substitution_are_not_verdicts() {
    let core = LeanCore::bundled().unwrap();
    let program = Program::prepare(&core, &fixture(&core)).unwrap();
    let job = program.job(Digest([6; 32]), &inputs(), limits()).unwrap();
    let mut session = program
        .session(
            &job,
            &inputs(),
            LocalLimits {
                max_steps: 1,
                checkpoints: 1,
            },
        )
        .unwrap();
    assert!(matches!(session.at(8), Err(Error::ExecutionLimit)));
    let mut other = job.clone();
    other.id = Digest([7; 32]);
    assert!(matches!(
        Judge::new(&program, &other, &inputs()),
        Err(Error::BindingMismatch)
    ));
    assert!(
        program
            .session(
                &job,
                &Inputs {
                    values: vec![Value::U64(9)],
                    heap: Heap::new()
                },
                LocalLimits::default()
            )
            .is_err()
    );
    assert!(
        program
            .commit_output(&job, &OutputData(vec![OutputValue::Buffer(vec![1])]))
            .is_err()
    );
}

#[test]
fn valid_leaf_and_terminal_padding_defend_provider() {
    let core = LeanCore::bundled().unwrap();
    let program = Program::prepare(&core, &fixture(&core)).unwrap();
    let job = program.job(Digest([8; 32]), &inputs(), limits()).unwrap();
    let (a, result) = setup(
        job.clone(),
        program.commit_output(&job, &output(4)).unwrap(),
    );
    let judge = Judge::new(&program, &job, &inputs()).unwrap();
    for selection in [Half::First, Half::Second] {
        let mut state = open(&judge, &a, &result);
        let mut session = program
            .session(&job, &inputs(), LocalLimits::default())
            .unwrap();
        let (ticks, hash, opening) = session.trace_claim(result.output).unwrap();
        state = arbiter::apply(
            &judge,
            context(&a.agreement, Party::Provider, 11),
            Some(&state),
            Action::ClaimTrace {
                previous: state.position(),
                ticks,
                state: hash,
                opening,
            },
        )
        .unwrap();
        let mut height = 12;
        while let Stage::AwaitMidpoint(cursor) = state.stage().clone() {
            let midpoint = session.expand(&cursor).unwrap();
            state = arbiter::apply(
                &judge,
                context(&a.agreement, Party::Provider, height),
                Some(&state),
                Action::CommitMidpoint {
                    previous: state.position(),
                    midpoint,
                },
            )
            .unwrap();
            height += 1;
            state = arbiter::apply(
                &judge,
                context(&a.agreement, Party::Challenger, height),
                Some(&state),
                Action::Choose {
                    previous: state.position(),
                    half: selection,
                },
            )
            .unwrap();
            height += 1;
        }
        let Stage::AwaitStep(cursor) = state.stage() else {
            panic!()
        };
        let action = Action::OpenStep {
            previous: state.position(),
            before: session.open(cursor.lo, cursor.before).unwrap(),
            after: session.open(cursor.hi, cursor.after).unwrap(),
        };
        let resolved = arbiter::apply(
            &judge,
            context(&a.agreement, Party::Provider, height),
            Some(&state),
            action,
        )
        .unwrap();
        assert_eq!(resolved.outcome(), Some(&Outcome::ValidStep));
    }
}

#[test]
fn malformed_openings_and_stale_rounds_leave_the_game_unchanged() {
    let core = LeanCore::bundled().unwrap();
    let program = Program::prepare(&core, &fixture(&core)).unwrap();
    let job = program.job(Digest([9; 32]), &inputs(), limits()).unwrap();
    let (a, result) = setup(
        job.clone(),
        program.commit_output(&job, &output(4)).unwrap(),
    );
    let judge = Judge::new(&program, &job, &inputs()).unwrap();
    let mut state = open(&judge, &a, &result);
    let mut session = program
        .session(&job, &inputs(), LocalLimits::default())
        .unwrap();
    let (ticks, hash, opening) = session.trace_claim(result.output).unwrap();
    let before = state.to_bytes().unwrap();
    let bad = Action::ClaimTrace {
        previous: state.position(),
        ticks,
        state: Digest([0; 32]),
        opening: opening.clone(),
    };
    assert!(matches!(
        arbiter::apply(
            &judge,
            context(&a.agreement, Party::Provider, 11),
            Some(&state),
            bad
        ),
        Err(Error::InvalidOpening)
    ));
    assert_eq!(state.to_bytes().unwrap(), before);
    state = arbiter::apply(
        &judge,
        context(&a.agreement, Party::Provider, 11),
        Some(&state),
        Action::ClaimTrace {
            previous: state.position(),
            ticks,
            state: hash,
            opening,
        },
    )
    .unwrap();
    let Stage::AwaitMidpoint(cursor) = state.stage().clone() else {
        panic!()
    };
    let stale = Action::CommitMidpoint {
        previous: state.position(),
        midpoint: session.expand(&cursor).unwrap(),
    };
    state = arbiter::apply(
        &judge,
        context(&a.agreement, Party::Provider, 12),
        Some(&state),
        stale.clone(),
    )
    .unwrap();
    assert!(
        arbiter::apply(
            &judge,
            context(&a.agreement, Party::Provider, 13),
            Some(&state),
            stale
        )
        .is_err()
    );
    let saved = State::from_trusted_bytes(&state.to_bytes().unwrap()).unwrap();
    assert_eq!(saved, state);
    let timeout = Action::Timeout {
        previous: saved.position(),
    };
    let expired = arbiter::apply(
        &judge,
        context(&a.agreement, Party::Provider, saved.deadline()),
        Some(&saved),
        timeout,
    )
    .unwrap();
    assert_eq!(
        expired.outcome(),
        Some(&Outcome::Timeout(Party::Challenger))
    );
}

#[test]
fn batched_replay_respects_exact_cumulative_budgets_and_free_padding() {
    let core = LeanCore::bundled().unwrap();
    let program = Program::prepare(&core, &fixture(&core)).unwrap();
    let job = program.job(Digest([11; 32]), &inputs(), limits()).unwrap();
    let claim = program.commit_output(&job, &output(4)).unwrap();
    // Producing a trace opening must not replay it a second time when only the
    // initial checkpoint is retained.
    program
        .session(
            &job,
            &inputs(),
            LocalLimits {
                max_steps: 4,
                checkpoints: 1,
            },
        )
        .unwrap()
        .trace_claim(claim)
        .unwrap();
    for budget in [0, 3] {
        let mut session = program
            .session(
                &job,
                &inputs(),
                LocalLimits {
                    max_steps: budget,
                    checkpoints: 2,
                },
            )
            .unwrap();
        assert!(session.at(0).is_ok());
        assert!(matches!(session.at(8), Err(Error::ExecutionLimit)));
        assert!(matches!(session.at(1), Err(Error::ExecutionLimit)));
    }
    let mut session = program
        .session(
            &job,
            &inputs(),
            LocalLimits {
                max_steps: 4,
                checkpoints: 3,
            },
        )
        .unwrap();
    session.at(2).unwrap();
    let end = session.at(4).unwrap();
    assert_eq!(
        session.at(8).unwrap().export().unwrap(),
        end.export().unwrap()
    );
    session.trace_claim(claim).unwrap();
    assert!(matches!(
        session.trace_claim(program.commit_output(&job, &output(5)).unwrap()),
        Err(Error::OutputMismatch)
    ));
    // A request before the saved checkpoints would require replay after the
    // cumulative budget is exhausted, even though later padded ticks are free.
    assert!(matches!(session.at(1), Err(Error::ExecutionLimit)));
}

#[test]
fn stopped_states_pad_without_becoming_successful_outputs() {
    let core = LeanCore::bundled().unwrap();
    for (body, budget, expected) in [
        (
            json!({"kind":"skip"}),
            1,
            catena_core::ExecutionStatus::Halted,
        ),
        (
            json!({"kind":"barrier","args":"0"}),
            0,
            catena_core::ExecutionStatus::Blocked,
        ),
        (
            json!({"kind":"assign","args":["x",{"kind":"div","args":[
                {"kind":"lit","args":{"kind":"u64","args":"1"}},
                {"kind":"lit","args":{"kind":"u64","args":"0"}}
            ]}]}),
            1,
            catena_core::ExecutionStatus::Faulted,
        ),
    ] {
        let p = core
            .load_test_program(
                &serde_json::to_vec(&json!({
                    "schema_version":1,"semantics_version":"catena-canonical-v1",
                    "status":"decoded_program","declaration":"stopped",
                    "ast":{"parameters":[],"outputs":[],"body":body}
                }))
                .unwrap(),
            )
            .unwrap();
        let verified = VerifiedProgram::from_backend_verification(p, json!({"fixture":true}));
        let program = Program::prepare(&core, &verified).unwrap();
        let inputs = Inputs {
            values: vec![],
            heap: Heap::new(),
        };
        let job = program.job(Digest([12; 32]), &inputs, limits()).unwrap();
        let claim = program.commit_output(&job, &OutputData(vec![])).unwrap();
        let mut session = program
            .session(
                &job,
                &inputs,
                LocalLimits {
                    max_steps: budget,
                    checkpoints: 2,
                },
            )
            .unwrap();
        let state = session.at(8).unwrap();
        assert_eq!(state.execution_status().unwrap(), expected);
        assert!(matches!(
            session.trace_claim(claim),
            Err(Error::UnsuccessfulExecution)
        ));
    }
}

#[test]
fn malformed_return_is_a_backend_error_not_a_verdict() {
    let core = LeanCore::bundled().unwrap();
    let verified = fixture(&core);
    let program = Program::prepare(&core, &verified).unwrap();
    let job = program.job(Digest([13; 32]), &inputs(), limits()).unwrap();
    let claim = program.commit_output(&job, &output(4)).unwrap();
    let (a, result) = setup(job.clone(), claim);
    let judge = Judge::new(&program, &job, &inputs()).unwrap();
    let state = open(&judge, &a, &result);
    let mut session = program
        .session(&job, &inputs(), LocalLimits::default())
        .unwrap();
    let end = session.at(8).unwrap();
    let mut snapshot: serde_json::Value = serde_json::from_slice(&end.export().unwrap()).unwrap();
    snapshot["machine"]["configuration"]["control"]["args"] = json!([]);
    let machine = core.machine(ProgramUse::Verified(&verified)).unwrap();
    let malformed = machine
        .restore(&serde_json::to_vec(&snapshot).unwrap())
        .unwrap();
    let previous = state.to_bytes().unwrap();
    let action = Action::ClaimTrace {
        previous: state.position(),
        ticks: 8,
        state: program.state_commitment(&job, &malformed).unwrap(),
        opening: malformed.export().unwrap(),
    };
    assert!(matches!(
        arbiter::apply(
            &judge,
            context(&a.agreement, Party::Provider, 11),
            Some(&state),
            action
        ),
        Err(Error::Backend(_))
    ));
    assert_eq!(state.to_bytes().unwrap(), previous);
}
