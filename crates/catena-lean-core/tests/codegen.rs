#[path = "support/syntax.rs"]
mod ast;
use ast::{
    AExpr as A, BExpr as B, Location, Parameter, SharedDecl, Stmt as S, ThreadField, Value as V,
    ValueType as T,
};
use catena_core::CoreBackend;
use catena_core::codegen::Dialect;
#[path = "support/generate.rs"]
mod generate;
use generate::codegen;
use std::{fs, process::Command};
fn var(n: &str) -> Box<A> {
    Box::new(A::Var(n.into()))
}
fn u(n: u64) -> Box<A> {
    Box::new(A::Lit(V::U64(n.to_string())))
}
fn nat(n: &str) -> Box<A> {
    Box::new(A::Lit(V::Nat(n.into())))
}
fn sequence(xs: Vec<S>) -> S {
    xs.into_iter()
        .rev()
        .fold(S::Skip, |tail, s| S::Seq(Box::new(s), Box::new(tail)))
}
fn parameter(name: &str, value_type: T) -> Parameter {
    Parameter {
        name: name.into(),
        value_type,
    }
}
fn program(parameters: Vec<Parameter>, body: S) -> ast::Program {
    ast::Program { parameters, body }
}

#[path = "support/codegen.rs"]
mod cpp_test;
fn run_cpp(source: &str, main: &str, _dialect: Dialect) {
    cpp_test::run_cpp(source, main)
}

#[test]
fn scalar_semantics_and_variable_length_returns() {
    let p = program(
        vec![parameter("mode", T::U64)],
        sequence(vec![
            S::Assign("x".into(), u(u64::MAX)),
            S::Assign("x".into(), Box::new(A::Add(var("x"), u(2)))),
            S::IfThenElse(
                Box::new(B::Eq(var("mode"), u(0))),
                Box::new(S::Ret(vec![])),
                Box::new(S::Skip),
            ),
            S::Ret(vec![
                *var("x"),
                A::Sub(nat("0"), nat("1")),
                A::Div(nat("23"), nat("0")),
                A::Mod(nat("23"), nat("0")),
                A::ToU64(nat("18446744073709551617")),
                A::Lit(V::F32("2147483648".into())),
                A::Lit(V::Bf16("32705".into())),
                A::Mul(
                    Box::new(A::Lit(V::U8("255".into()))),
                    Box::new(A::Lit(V::U8("255".into()))),
                ),
            ]),
        ]),
    );
    for dialect in [Dialect::Cuda, Dialect::Hip] {
        let module = codegen(&p, "scalar", dialect).unwrap();
        run_cpp(
            &module.source,
            r#"
int main(){ catena_result r{}; catena_fn_scalar(0,&r); catena_assert(r.returned&&r.count==0);catena_result_free(&r);
 catena_fn_scalar(1,&r); catena_assert(r.count==8 && r.values[0].bits==1);
 catena_assert(catena_nat(r.values[1].nat)==catena_nat(0)); catena_assert(catena_nat(r.values[2].nat)==catena_nat(0));
 catena_assert(catena_nat(r.values[3].nat)==catena_nat(23));catena_assert(r.values[4].bits==1);
 catena_assert(r.values[5].bits==2147483648ULL && r.values[6].bits==32705 && r.values[7].bits==1);catena_result_free(&r);
 auto big=catena_nat::decimal("340282366920938463463374607431768211456");
 catena_assert((big*big)/big==big);catena_assert((big+catena_nat(17))%big==catena_nat(17));
 catena_assert(catena_bits(catena_max(catena_f32(0x80000000),0.0f))==0x80000000);
 catena_assert(catena_bits(catena_max(catena_f32(0x7fc01234),1.0f))==0x7fc01234);
}
"#,
            dialect,
        );
    }
}

#[test]
fn kernels_capture_snapshots_shared_memory_and_naturals() {
    let tid = || Box::new(A::Thread(ThreadField::InBlockThreadId));
    let p = program(
        vec![parameter("out", T::Buffer), parameter("n", T::Nat)],
        sequence(vec![
            S::Call(vec!["g".into()], "grid.make".into(), vec![*u(2), *u(4)]),
            S::Assign("x".into(), u(7)),
            S::ParallelFor(
                "g".into(),
                Box::new(sequence(vec![
                    S::Call(
                        vec!["byte".into()],
                        "u64.to-u8".into(),
                        vec![A::ToU64(Box::new(A::Add(
                            var("n"),
                            Box::new(A::ToNat(tid())),
                        )))],
                    ),
                    S::Write(
                        Location {
                            memory: "tile".into(),
                            index: *tid(),
                        },
                        var("byte"),
                    ),
                    S::Barrier("0".into()),
                    S::Read(
                        "byte".into(),
                        Location {
                            memory: "tile".into(),
                            index: A::Mod(Box::new(A::Add(tid(), u(1))), u(4)),
                        },
                    ),
                    S::Write(
                        Location {
                            memory: "out".into(),
                            index: A::Thread(ThreadField::ThreadId),
                        },
                        var("byte"),
                    ),
                    S::Assign("x".into(), u(99)),
                    S::Barrier("1".into()),
                    S::Ret(vec![]),
                ])),
                vec![SharedDecl {
                    name: "tile".into(),
                    size: *u(4),
                }],
            ),
            S::Ret(vec![*var("x")]),
        ]),
    );
    for dialect in [Dialect::Cuda, Dialect::Hip] {
        let m = codegen(&p, "capture", dialect).unwrap();
        assert_eq!(m.source.matches("__global__ void").count(), 1);
        run_cpp(
            &m.source,
            r#"
int main(){uint8_t out[8]={};catena_nat n(10);catena_result r{};
 catena_fn_capture({out,8,1},n.view(),&r);catena_assert(r.count==1&&r.values[0].bits==7);
 for(int i=0;i<8;++i)catena_assert(out[i]==10+(i+1)%4);catena_result_free(&r);}
"#,
            dialect,
        );
    }
}

#[test]
fn rejects_unsupported_domains_types_and_memory() {
    let invalid = vec![
        S::Barrier("0".into()),
        S::Ret(vec![A::Thread(ThreadField::ThreadId)]),
        S::Ret(vec![A::Add(u(1), nat("2"))]),
        S::Call(vec!["x".into()], "foreign".into(), vec![]),
        S::Read(
            "x".into(),
            Location {
                memory: "missing".into(),
                index: *u(0),
            },
        ),
        S::Ret(vec![A::Var("missing".into())]),
        S::IfThenElse(
            Box::new(B::Eq(
                Box::new(A::Lit(V::Shared("s".into()))),
                Box::new(A::Lit(V::Shared("s".into()))),
            )),
            Box::new(S::Skip),
            Box::new(S::Skip),
        ),
        sequence(vec![
            S::Assign("x".into(), u(1)),
            S::WhileDo(
                Box::new(B::Lit(false)),
                Box::new(S::Assign("x".into(), nat("2"))),
            ),
        ]),
        sequence(vec![
            S::IfThenElse(
                Box::new(B::Lit(true)),
                Box::new(S::Assign("x".into(), u(1))),
                Box::new(S::Assign("x".into(), nat("2"))),
            ),
            S::Ret(vec![*var("x")]),
        ]),
        sequence(vec![
            S::Call(vec!["g".into()], "grid.make".into(), vec![*u(1), *u(1)]),
            S::ParallelFor(
                "g".into(),
                Box::new(S::ParallelFor("g".into(), Box::new(S::Skip), vec![])),
                vec![],
            ),
        ]),
    ];
    for body in invalid {
        assert!(codegen(&program(vec![], body), "invalid", Dialect::Cuda).is_err());
    }
}

#[test]
fn deterministic_symbols_and_ir_validation() {
    let p = program(
        vec![parameter("x\"; injected", T::U64)],
        S::Ret(vec![*var("x\"; injected")]),
    );
    let a = codegen(&p, "a-b", Dialect::Cuda).unwrap();
    assert_eq!(a.source, codegen(&p, "a-b", Dialect::Cuda).unwrap().source);
    assert_ne!(
        a.functions[0].symbol,
        codegen(&p, "a_2db", Dialect::Cuda).unwrap().functions[0].symbol
    );
    assert!(!a.source.contains("injected"));
    assert!(
        codegen(
            &program(vec![], S::Barrier("0".into())),
            "test",
            Dialect::Cuda
        )
        .is_err()
    );
}

#[test]
fn memory_identity_binding_and_host_byte_access() {
    let p = program(
        vec![parameter("arena", T::Buffer), parameter("alias", T::Mem)],
        S::IfThenElse(
            Box::new(B::Eq(
                Box::new(A::BufferRef(var("arena"))),
                Box::new(A::Lit(V::Mem("arena".into()))),
            )),
            Box::new(sequence(vec![
                S::Read(
                    "byte".into(),
                    Location {
                        memory: "alias".into(),
                        index: *u(0),
                    },
                ),
                S::Write(
                    Location {
                        memory: "arena".into(),
                        index: *u(1),
                    },
                    var("byte"),
                ),
                // Assigning a buffer local does not rebind the ABI memory environment.
                S::Assign(
                    "arena".into(),
                    Box::new(A::Lit(V::Buffer(ast::Buffer {
                        memory: "other".into(),
                        byte_length: "0".into(),
                    }))),
                ),
                S::Read(
                    "byte".into(),
                    Location {
                        memory: "arena".into(),
                        index: *u(1),
                    },
                ),
                S::Ret(vec![*var("byte")]),
            ])),
            Box::new(S::Ret(vec![*u(1)])),
        ),
    );
    let m = codegen(&p, "identity", Dialect::Cuda).unwrap();
    assert_eq!(m.memory_identities["arena"], 1);
    assert_eq!(m.memory_identities["other"], 2);
    run_cpp(
        &m.source,
        r#"
int main(){uint8_t bytes[2]={42,0};catena_memory mem{bytes,2,1};catena_result r{};
 catena_fn_identity(mem,mem,&r);catena_assert(bytes[1]==42&&r.values[0].bits==42);catena_result_free(&r);
 mem.identity=3;catena_fn_identity(mem,mem,&r);catena_assert(r.values[0].bits==1);catena_result_free(&r);}
"#,
        Dialect::Cuda,
    );
}

#[test]
fn stdlib_and_float_encoding_round_trips() {
    let mut statements = vec![S::Assign(
        "x".into(),
        Box::new(A::Lit(V::F32("1065353216".into()))),
    )];
    for name in ["f32.neg", "f32.sqrt", "f32.exp", "f32.sin", "f32.cos"] {
        statements.push(S::Call(vec!["r".into()], name.into(), vec![*var("x")]));
    }
    for name in ["f32.pow", "f32.max"] {
        statements.push(S::Call(
            vec!["r".into()],
            name.into(),
            vec![*var("x"), *var("x")],
        ));
    }
    statements.extend([
        S::Call(vec!["bf".into()], "f32.to-bf16".into(), vec![*var("x")]),
        S::Call(vec!["f".into()], "bf16.to-f32".into(), vec![*var("bf")]),
        S::Call(
            vec!["bits".into()],
            "f32.bits-to-u64".into(),
            vec![*var("f")],
        ),
        S::Call(
            vec!["f".into()],
            "u64.bits-to-f32".into(),
            vec![*var("bits")],
        ),
        S::Call(vec!["byte".into()], "u64.to-u8".into(), vec![*u(511)]),
        S::Call(vec!["word".into()], "u8.to-u64".into(), vec![*var("byte")]),
        S::Call(
            vec!["numeric".into()],
            "u64.to-f32".into(),
            vec![*var("word")],
        ),
        S::Ret(vec![
            *var("bf"),
            *var("bits"),
            *var("word"),
            *var("numeric"),
        ]),
    ]);
    let p = program(vec![], sequence(statements));
    for dialect in [Dialect::Cuda, Dialect::Hip] {
        let m = codegen(&p, "stdlib", dialect).unwrap();
        run_cpp(
            &m.source,
            r#"
int main(){catena_result r{};catena_fn_stdlib(&r);catena_assert(r.count==4);
 catena_assert(r.values[0].bits==0x3f80 && r.values[1].bits==0x3f800000 && r.values[2].bits==255);
 catena_assert(catena_f32(r.values[3].bits)==255.0f);catena_result_free(&r);}
"#,
            dialect,
        );
    }
}

#[test]
#[ignore = "requires CATENA_TEST_GPU_COMPILER=nvcc or hipcc and CATENA_TEST_GPU_DIALECT=cuda or hip"]
fn native_gpu_compiler_smoke() {
    let dialect = match std::env::var("CATENA_TEST_GPU_DIALECT").unwrap().as_str() {
        "cuda" => Dialect::Cuda,
        "hip" => Dialect::Hip,
        _ => panic!("invalid dialect"),
    };
    let p = program(
        vec![parameter("out", T::Buffer), parameter("n", T::Nat)],
        sequence(vec![
            S::Call(vec!["g".into()], "grid.make".into(), vec![*u(1), *u(4)]),
            S::ParallelFor(
                "g".into(),
                Box::new(sequence(vec![
                    S::Assign(
                        "x".into(),
                        Box::new(A::ToU64(Box::new(A::Mul(var("n"), nat("2"))))),
                    ),
                    S::Call(vec!["byte".into()], "u64.to-u8".into(), vec![*var("x")]),
                    S::Write(
                        Location {
                            memory: "out".into(),
                            index: A::Thread(ThreadField::ThreadId),
                        },
                        var("byte"),
                    ),
                    S::Barrier("0".into()),
                    S::Ret(vec![]),
                ])),
                vec![SharedDecl {
                    name: "scratch".into(),
                    size: *u(4),
                }],
            ),
            S::Ret(vec![]),
        ]),
    );
    let module = codegen(&p, "native", dialect).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(if dialect == Dialect::Cuda {
        "test.cu"
    } else {
        "test.hip"
    });
    fs::write(&path, module.source).unwrap();
    let output = Command::new(std::env::var("CATENA_TEST_GPU_COMPILER").unwrap())
        .args(module.compiler_flags)
        .arg("-c")
        .arg(path)
        .arg("-o")
        .arg(dir.path().join("test.o"))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn natural_runtime_matches_independent_integer_results() {
    let p = program(vec![], S::Ret(vec![]));
    let module = codegen(&p, "nat", Dialect::Cuda).unwrap();
    let mut main = String::from("int main(){\n");
    let mut seed = 0x9e3779b97f4a7c15u64;
    for _ in 0..64 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let a = u128::from(seed);
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let b = u128::from(seed | 1);
        for (op, expected) in [
            ("+", a + b),
            ("-", a.saturating_sub(b)),
            ("*", a * b),
            ("/", a / b),
            ("%", a % b),
        ] {
            main += &format!(
                "catena_assert((catena_nat::decimal(\"{a}\") {op} catena_nat::decimal(\"{b}\"))==catena_nat::decimal(\"{expected}\"));\n"
            );
        }
        let product = a * b;
        main += &format!(
            "catena_assert(catena_nat::decimal(\"{product}\")/catena_nat::decimal(\"{b}\")==catena_nat::decimal(\"{a}\"));\n"
        );
    }
    main += "}\n";
    run_cpp(&module.source, &main, Dialect::Cuda);
}

#[test]
#[ignore = "requires CATENA_TEST_EXPORT and CATENA_TEST_PROGRAM for a TiledMatmul Lean export"]
fn tiled_matmul_generated_bodies_match_reference() {
    let bytes = fs::read(std::env::var("CATENA_TEST_EXPORT").unwrap()).unwrap();
    let name = std::env::var("CATENA_TEST_PROGRAM").unwrap();
    let core = catena_lean_core::LeanCore::bundled().unwrap();
    let program = core.load_program(&bytes, &name).unwrap();
    let p: ast::Program =
        serde_json::from_value(core.inspect_test_program(&program).unwrap()["ast"].clone())
            .unwrap();
    for dialect in [Dialect::Cuda, Dialect::Hip] {
        let m = codegen(&p, "matmul", dialect).unwrap();
        run_cpp(
            &m.source,
            r#"
int main(){
 for(uint64_t tile=1;tile<=3;++tile) for(uint64_t rows=1;rows<=5;rows+=2) {
  const uint64_t cols=5,k=7;std::vector<uint8_t>a(rows*k),b(k*cols),c(rows*cols,99);
  for(size_t i=0;i<a.size();++i)a[i]=uint8_t(i*17+201);
  for(size_t i=0;i<b.size();++i)b[i]=uint8_t(i*13+129);
  catena_result r{};catena_memory av{a.data(),a.size(),1},bv{b.data(),b.size(),2},cv{c.data(),c.size(),3};
  catena_fn_matmul(av,bv,cv,rows,cols,k,tile,&r);catena_assert(r.returned&&r.count==0);catena_result_free(&r);
  for(uint64_t i=0;i<rows;++i)for(uint64_t j=0;j<cols;++j){uint8_t sum=0;for(uint64_t q=0;q<k;++q)sum=uint8_t(sum+a[i*k+q]*b[q*cols+j]);catena_assert(c[i*cols+j]==sum);}
  catena_fn_matmul(av,bv,cv,rows,cols,k,0,&r);catena_assert(r.count==1&&r.values[0].bits==1);catena_result_free(&r);
  catena_fn_matmul(av,bv,cv,UINT64_MAX,UINT64_MAX,UINT64_MAX,UINT64_MAX,&r);catena_assert(r.count==1&&r.values[0].bits==1);catena_result_free(&r);
 }
}
"#,
            dialect,
        );
    }
}
