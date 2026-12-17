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
    ast::Program {
        parameters,
        body,
        outputs: None,
    }
}

#[path = "support/codegen.rs"]
mod cpp_test;
fn run_cpp(source: &str, main: &str, _dialect: Dialect) {
    cpp_test::run_cpp(source, main)
}

#[test]
fn host_lifetimes_allocate_free_and_launch_with_existing_memory_operations() {
    use serde_json::json;
    let ret = json!({"kind":"ret", "args":[*var("dst")]});
    let kernel = sequence(vec![
        S::Call(
            vec!["grid".into()],
            "grid.make".into(),
            vec![*u(1), *var("n")],
        ),
        S::ParallelFor(
            "grid".into(),
            Box::new(S::Write(
                Location {
                    memory: "dst".into(),
                    index: A::Thread(ThreadField::ThreadId),
                },
                Box::new(A::Lit(V::U8("42".into()))),
            )),
            vec![],
        ),
    ]);
    let host = json!({"kind":"memAlloc", "args":["scratch", *var("n"),
        {"kind":"memFree", "args":["scratch",
            {"kind":"memAlloc", "args":["dst", *var("n"),
                {"kind":"ifThenElse", "args":[B::Eq(var("n"), u(0)), ret,
                    {"kind":"seq", "args":[kernel, ret]}]}
            ]}
        ]}
    ]});
    let p = json!({"parameters":[parameter("n", T::U64)], "body":host,
        "outputs":[T::Mem]});
    for dialect in [Dialect::Cuda, Dialect::Hip] {
        let module = codegen(&p, "lifetimes", dialect).unwrap();
        let main = r#"
#include <sys/wait.h>
#include <sys/resource.h>
#include <unistd.h>
#include <signal.h>
int main() {
    catena_set_next_identity(50);
    catena_memory out{};
    @ENTRY@(4,&out);
    if(out.bytes!=4 || out.identity!=51 || test_frees!=1) return 1;
    for(size_t i=0;i<4;++i) if(out.data[i]!=42) return 2;
    cudaFree(out.data);
    @ENTRY@(0,&out);
    if(out.bytes || out.data || test_frees!=2) return 3;
    // Exercise the generated GPU error handler in a child process.
    auto child=fork();
    if(child<0) return 4;
    if(child==0) {
        struct rlimit limit{0,0}; setrlimit(RLIMIT_CORE,&limit);
        catena_gpu_check(1);
        _exit(1);
    }
    int status=0;
    if(waitpid(child,&status,0)!=child || !WIFSIGNALED(status) || WTERMSIG(status)!=SIGABRT) return 5;
}
"#
        .replace("@ENTRY@", &module.functions[0].symbol);
        run_cpp(&module.source, &main, dialect);
    }
}

#[test]
fn scalar_semantics_and_fixed_typed_returns() {
    let p = program(
        vec![parameter("mode", T::U64)],
        sequence(vec![
            S::Assign("x".into(), u(u64::MAX)),
            S::Assign("x".into(), Box::new(A::Add(var("x"), u(2)))),
            S::Ret(vec![
                *var("x"),
                A::Sub(u(0), u(1)),
                A::Div(u(23), u(2)),
                A::Mod(u(23), u(2)),
                A::Add(u(u64::MAX), u(2)),
                A::Lit(V::F32("2147483648".into())),
                A::Lit(V::U16("32705".into())),
                A::ToU64(Box::new(A::Mul(
                    Box::new(A::Lit(V::U8("255".into()))),
                    Box::new(A::Lit(V::U8("255".into()))),
                ))),
            ]),
        ]),
    );
    for dialect in [Dialect::Cuda, Dialect::Hip] {
        let module = codegen(&p, "scalar", dialect).unwrap();
        run_cpp(
            &module.source,
            r#"
int main(){ uint64_t a,b,c,d,e,h; float f; uint16_t g;
 catena_fn_scalar(1,&a,&b,&c,&d,&e,&f,&g,&h);
 catena_assert(a==1 && b==UINT64_MAX && c==11 && d==1 && e==1);
 catena_assert(catena_bits(f)==2147483648ULL && g==32705 && h==1);
 catena_assert(catena_bits(catena_max(catena_f32(0x80000000),0.0f))==0x80000000);
 catena_assert(catena_bits(catena_max(catena_f32(0x7fc01234),1.0f))==0x7fc01234);
}
"#,
            dialect,
        );
    }
}

#[test]
fn kernels_capture_snapshots_and_shared_memory() {
    let tid = || Box::new(A::Thread(ThreadField::InBlockThreadId));
    let p = program(
        vec![parameter("out", T::Mem), parameter("n", T::U64)],
        sequence(vec![
            S::Call(vec!["g".into()], "grid.make".into(), vec![*u(2), *u(4)]),
            S::Assign("x".into(), u(7)),
            S::ParallelFor(
                "g".into(),
                Box::new(sequence(vec![
                    S::Call(
                        vec!["byte".into()],
                        "u64.to-u8".into(),
                        vec![A::ToU64(Box::new(A::Add(var("n"), tid())))],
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
int main(){uint8_t out[8]={};uint64_t n=10;uint64_t r=0;
 catena_fn_capture({out,8,1},n,&r);catena_assert(r==7);
 for(int i=0;i<8;++i)catena_assert(out[i]==10+(i+1)%4);}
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
        S::Ret(vec![A::Add(u(1), Box::new(A::Lit(V::U32("2".into()))))]),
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
                Box::new(S::Assign("x".into(), Box::new(A::Lit(V::U32("2".into()))))),
            ),
        ]),
        sequence(vec![
            S::IfThenElse(
                Box::new(B::Lit(true)),
                Box::new(S::Assign("x".into(), u(1))),
                Box::new(S::Assign("x".into(), Box::new(A::Lit(V::U32("2".into()))))),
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
        vec![parameter("arena", T::Mem)],
        S::IfThenElse(
            Box::new(B::SameMemory(
                var("arena"),
                Box::new(A::Lit(V::Mem(ast::Mem {
                    memory: "arena".into(),
                    byte_length: "0".into(),
                }))),
            )),
            Box::new(sequence(vec![
                S::Read(
                    "byte".into(),
                    Location {
                        memory: "arena".into(),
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
                    Box::new(A::Lit(V::Mem(ast::Mem {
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
                S::Ret(vec![A::ToU64(var("byte"))]),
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
int main(){uint8_t bytes[2]={42,0};catena_memory mem{bytes,2,1};uint64_t r=0;
 catena_fn_identity(mem,&r);catena_assert(bytes[1]==42&&r==42);
 mem.identity=3;catena_fn_identity(mem,&r);catena_assert(r==1);}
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
        S::Ret(vec![*var("f"), *var("bits"), *var("word"), *var("numeric")]),
    ]);
    let p = program(vec![], sequence(statements));
    for dialect in [Dialect::Cuda, Dialect::Hip] {
        let m = codegen(&p, "stdlib", dialect).unwrap();
        run_cpp(
            &m.source,
            r#"
int main(){float a,d;uint64_t b,c;catena_fn_stdlib(&a,&b,&c,&d);
 catena_assert(catena_bits(a)==0x3f800000 && b==0x3f800000 && c==255 && d==255.0f);}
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
        vec![parameter("out", T::Mem), parameter("n", T::U64)],
        sequence(vec![
            S::Call(vec!["g".into()], "grid.make".into(), vec![*u(1), *u(4)]),
            S::ParallelFor(
                "g".into(),
                Box::new(sequence(vec![
                    S::Assign(
                        "x".into(),
                        Box::new(A::ToU64(Box::new(A::Mul(var("n"), u(2))))),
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
  uint64_t r=0;catena_memory av{a.data(),a.size(),1},bv{b.data(),b.size(),2},cv{c.data(),c.size(),3};
  catena_fn_matmul(av,bv,cv,rows,cols,k,tile,&r);catena_assert(r==0);
  for(uint64_t i=0;i<rows;++i)for(uint64_t j=0;j<cols;++j){uint8_t sum=0;for(uint64_t q=0;q<k;++q)sum=uint8_t(sum+a[i*k+q]*b[q*cols+j]);catena_assert(c[i*cols+j]==sum);}
  catena_fn_matmul(av,bv,cv,rows,cols,k,0,&r);catena_assert(r==1);
  catena_fn_matmul(av,bv,cv,UINT64_MAX,UINT64_MAX,UINT64_MAX,UINT64_MAX,&r);catena_assert(r==1);
 }
}
"#,
            dialect,
        );
    }
}

#[test]
fn public_abi_types_roundtrip_and_internal_types_are_rejected() {
    let types = [T::Bool, T::U16, T::U32, T::U64, T::F32];
    let parameters = types
        .into_iter()
        .enumerate()
        .map(|(i, t)| parameter(&format!("p{i}"), t))
        .collect();
    let body = S::Ret((0..5).map(|i| *var(&format!("p{i}"))).collect());
    let p = program(parameters, body);
    for dialect in [Dialect::Cuda, Dialect::Hip] {
        let m = codegen(&p, "abi", dialect).unwrap();
        run_cpp(
            &m.source,
            r#"int main(){uint8_t a;uint16_t b;uint32_t c;uint64_t d;float e;
            uint32_t bits=0x7fc01234; float input; memcpy(&input,&bits,4);
            catena_fn_abi(1,UINT16_MAX,UINT32_MAX,UINT64_MAX,input,&a,&b,&c,&d,&e);
            memcpy(&bits,&e,4);
            catena_assert(a==1 && b==UINT16_MAX && c==UINT32_MAX && d==UINT64_MAX && bits==0x7fc01234);}"#,
            dialect,
        );
    }
    for t in [T::Grid, T::Shared] {
        assert!(
            codegen(
                &program(vec![parameter("internal", t)], S::Ret(vec![])),
                "bad",
                Dialect::Cuda
            )
            .is_err()
        );
    }
    for v in [
        V::Grid(ast::Grid {
            block_count: "1".into(),
            threads_per_block: "1".into(),
        }),
        V::Shared("s".into()),
    ] {
        assert!(
            codegen(
                &program(vec![], S::Ret(vec![A::Lit(v)])),
                "bad",
                Dialect::Cuda
            )
            .is_err()
        );
    }
}

#[test]
fn added_integer_widths_preserve_wrapping_arithmetic() {
    for (t, max, one, limit) in [
        (T::U16, V::U16("65535".into()), V::U16("1".into()), 65535u64),
        (
            T::U32,
            V::U32("4294967295".into()),
            V::U32("1".into()),
            4294967295u64,
        ),
    ] {
        let literal = |v| Box::new(A::Lit(v));
        let p = program(
            vec![parameter("x", t)],
            S::Ret(vec![
                A::Add(var("x"), literal(one.clone())),
                A::Mul(var("x"), literal(max.clone())),
                A::ToU64(var("x")),
            ]),
        );
        let m = codegen(&p, "width", Dialect::Cuda).unwrap();
        run_cpp(
            &m.source,
            &format!(
                r#"int main(){{uint{width}_t a,b;uint64_t c;
            catena_fn_width(UINT64_C({limit}),&a,&b,&c);
            catena_assert(a==0 && b==1 && c==UINT64_C({limit}));}}"#,
                width = if limit == 65535 { 16 } else { 32 }
            ),
            Dialect::Cuda,
        );
    }
}

#[test]
fn machine_arithmetic_matches_modulo_and_checked_sizes_return_status() {
    let p = program(
        vec![parameter("x", T::U64), parameter("y", T::U64)],
        S::Ret(vec![
            A::Add(var("x"), var("y")),
            A::Sub(var("x"), var("y")),
            A::Mul(var("x"), var("y")),
            A::Div(var("x"), var("y")),
            A::Mod(var("x"), var("y")),
        ]),
    );
    let m = codegen(&p, "words", Dialect::Cuda).unwrap();
    assert!(!m.source.contains("catena_nat"));
    let mut main = String::from("int main(){uint64_t r[5]={};\n");
    let mut seed = u64::MAX;
    for _ in 0..64 {
        let x = seed;
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let y = seed | 1;
        main += &format!(
            "catena_fn_words(UINT64_C({x}),UINT64_C({y}),&r[0],&r[1],&r[2],&r[3],&r[4]);\n"
        );
        for (i, expected) in [
            x.wrapping_add(y),
            x.wrapping_sub(y),
            x.wrapping_mul(y),
            x / y,
            x % y,
        ]
        .iter()
        .enumerate()
        {
            main += &format!("catena_assert(r[{i}]==UINT64_C({expected}));\n");
        }
        main += "\n";
    }
    main += "}";
    run_cpp(&m.source, &main, Dialect::Cuda);

    let p = program(
        vec![parameter("mem", T::Mem), parameter("n", T::U64)],
        S::IfThenElse(
            Box::new(B::And(
                Box::new(B::Le(var("n"), u(u64::MAX / 4))),
                Box::new(B::Eq(
                    Box::new(A::MemSize(var("mem"))),
                    Box::new(A::Mul(var("n"), u(4))),
                )),
            )),
            Box::new(S::Ret(vec![*u(0)])),
            Box::new(S::Ret(vec![*u(1)])),
        ),
    );
    let m = codegen(&p, "size", Dialect::Cuda).unwrap();
    run_cpp(
        &m.source,
        r#"int main(){uint8_t bytes[4]={};uint64_t r=0;
        catena_fn_size({bytes,4,1},1,&r);catena_assert(r==0);
        catena_fn_size({nullptr,0,1},0,&r);catena_assert(r==0);
        catena_fn_size({nullptr,0,1},UINT64_C(1)<<62,&r);catena_assert(r==1);
        catena_fn_size({bytes,4,1},2,&r);catena_assert(r==1);
    }"#,
        Dialect::Cuda,
    );
}

#[test]
fn rejects_inconsistent_or_missing_host_outputs() {
    let mut p = program(
        vec![],
        S::IfThenElse(
            Box::new(B::Lit(true)),
            Box::new(S::Ret(vec![*u(0)])),
            Box::new(S::Ret(vec![])),
        ),
    );
    assert!(codegen(&p, "mismatch", Dialect::Cuda).is_err());
    p.outputs = Some(vec![T::U64]);
    p.body = S::Skip;
    assert!(codegen(&p, "fallthrough", Dialect::Cuda).is_err());
    p.body = S::Ret(vec![A::Lit(V::Bool(true))]);
    assert!(codegen(&p, "wrong_type", Dialect::Cuda).is_err());
    p.body = S::Ret(vec![*u(0)]);
    let m = codegen(&p, "typed", Dialect::Cuda).unwrap();
    assert_eq!(m.functions[0].outputs[0].kind, "u64");
    assert!(!m.source.contains("catena_result"));
}

#[test]
fn byte_and_bf16_public_abi_preserves_bits_and_aborts_on_native_faults() {
    let p = program(
        vec![
            parameter("byte", T::U8),
            parameter("bf", T::Bf16),
            parameter("divisor", T::U64),
        ],
        S::Ret(vec![
            *var("byte"),
            *var("bf"),
            A::Div(u(10), var("divisor")),
        ]),
    );
    for dialect in [Dialect::Cuda, Dialect::Hip] {
        let module = codegen(&p, "abibits", dialect).unwrap();
        assert_eq!(
            module.functions[0]
                .outputs
                .iter()
                .map(|t| t.kind.as_str())
                .collect::<Vec<_>>(),
            ["u8", "bf16", "u64"]
        );
        run_cpp(
            &module.source,
            r#"
int main() {
    uint8_t byte=0; uint16_t bf=0; uint64_t quotient=0;
    catena_fn_abibits(255,0x7fc1,2,&byte,&bf,&quotient);
    catena_assert(byte==255 && bf==0x7fc1 && quotient==5);
    test_expect_abort([&]{catena_fn_abibits(255,0x8000,0,&byte,&bf,&quotient);});
    catena_fn_abibits(255,0x8000,1,&byte,&bf,&quotient);
    catena_assert(bf==0x8000 && quotient==10);
}
"#,
            dialect,
        );
    }
}

#[test]
fn generated_entries_own_inputs_and_publish_memory_outputs_atomically() {
    let p = program(
        vec![parameter("mem", T::Mem), parameter("divisor", T::U64)],
        S::Ret(vec![*var("mem"), A::Div(u(10), var("divisor"))]),
    );
    let consume = program(vec![parameter("mem", T::Mem)], S::Ret(vec![]));
    let duplicate = program(
        vec![parameter("mem", T::Mem)],
        S::Ret(vec![*var("mem"), *var("mem")]),
    );
    for dialect in [Dialect::Cuda, Dialect::Hip] {
        let module = codegen(&p, "owned", dialect).unwrap();
        assert_eq!(module.schema_version, 7);
        run_cpp(
            &module.source,
            r#"
int main() {
    void* data=nullptr; cudaMalloc(&data,4);
    catena_memory output{}; uint64_t scalar=0;
    catena_fn_owned({static_cast<uint8_t*>(data),4,7},2,&output,&scalar);
    catena_assert(output.data==data && scalar==5 && test_frees==0);
    test_expect_abort([&]{catena_fn_owned(output,0,&output,&scalar);});
    cudaFree(output.data);
    catena_assert(test_frees==1 && test_allocations.empty());
}
"#,
            dialect,
        );
        let module = codegen(&consume, "consume", dialect).unwrap();
        run_cpp(
            &module.source,
            r#"
int main() { void* p=nullptr;cudaMalloc(&p,4);
 catena_fn_consume({static_cast<uint8_t*>(p),4,7});
 catena_assert(test_frees==1 && test_allocations.empty()); }
"#,
            dialect,
        );
        assert!(codegen(&duplicate, "duplicate", dialect).is_err());
    }
}

#[test]
fn scalar_codegen_omits_unused_native_support() {
    let p = program(vec![parameter("x", T::U64)], S::Ret(vec![*var("x")]));
    let module = codegen(&p, "scalar", Dialect::Cuda).unwrap();
    for unused in [
        "cuda_runtime.h",
        "catena_memory",
        "catena_mem_alloc",
        "catena_f32",
        "catena_last_error",
        "catch (",
        "std::vector",
    ] {
        assert!(!module.source.contains(unused), "unexpected {unused}");
    }
    run_cpp(
        &module.source,
        "int main(){ uint64_t out; catena_fn_scalar(42,&out); return out!=42; }",
        Dialect::Cuda,
    );
}

#[test]
fn conditional_and_loop_aliases_cleanup_exactly_once() {
    use serde_json::json;
    let select = S::IfThenElse(
        Box::new(B::Eq(var("pick"), u(0))),
        Box::new(S::Assign("chosen".into(), var("a"))),
        Box::new(S::Assign("chosen".into(), var("b"))),
    );
    let parameters = vec![
        parameter("a", T::Mem),
        parameter("b", T::Mem),
        parameter("pick", T::U64),
    ];
    let free_selected = json!({"parameters": parameters, "outputs":[],
        "body":{"kind":"seq", "args":[select,
            {"kind":"memFree", "args":["chosen", {"kind":"ret", "args":[]}]}]}});
    let loop_select = program(
        parameters,
        sequence(vec![
            S::Assign("chosen".into(), var("a")),
            S::Assign("i".into(), u(0)),
            S::WhileDo(
                Box::new(B::Not(Box::new(B::Eq(var("i"), var("pick"))))),
                Box::new(sequence(vec![
                    S::Assign("chosen".into(), var("b")),
                    S::Assign("i".into(), Box::new(A::Add(var("i"), u(1)))),
                ])),
            ),
            S::Ret(vec![*var("chosen")]),
        ]),
    );
    for dialect in [Dialect::Cuda, Dialect::Hip] {
        let module = codegen(&free_selected, "free_selected", dialect).unwrap();
        assert!(!module.source.contains("std::vector"));
        run_cpp(
            &module.source,
            r#"
int main() {
    for(uint64_t pick=0;pick<2;++pick) {
        void *a,*b; cudaMalloc(&a,4); cudaMalloc(&b,4);
        catena_fn_free_5fselected({static_cast<uint8_t*>(a),4,1},{static_cast<uint8_t*>(b),4,2},pick);
        catena_assert(test_allocations.empty() && test_free_calls==2*(pick+1));
    }
}"#,
            dialect,
        );
        let module = codegen(&loop_select, "loop_select", dialect).unwrap();
        run_cpp(
            &module.source,
            r#"
int main() {
    for(uint64_t pick=0;pick<3;++pick) {
        void *a,*b; cudaMalloc(&a,4); cudaMalloc(&b,4); catena_memory out{};
        catena_fn_loop_5fselect({static_cast<uint8_t*>(a),4,1},{static_cast<uint8_t*>(b),4,2},pick,&out);
        catena_assert(out.data==(pick ? b : a) && test_free_calls==2*pick+1);
        cudaFree(out.data);
        catena_assert(test_allocations.empty() && test_free_calls==2*(pick+1));
    }
}"#,
            dialect,
        );
    }
}

#[test]
fn overwritten_allocations_and_program_error_returns_free_unreturned_memory() {
    use serde_json::json;
    let p = json!({"parameters":[parameter("fail", T::Bool)], "outputs":[T::U64],
    "body":{"kind":"memAlloc", "args":["m",*u(4),
        {"kind":"memAlloc", "args":["m",*u(4),
            {"kind":"ifThenElse", "args":[B::Eq(var("fail"),Box::new(A::Lit(V::Bool(true)))),
                {"kind":"ret", "args":[*u(1)]},
                {"kind":"memFree", "args":["m",{"kind":"ret", "args":[*u(0)]}]}]}
        ]}
    ]}});
    for dialect in [Dialect::Cuda, Dialect::Hip] {
        let module = codegen(&p, "overwrite", dialect).unwrap();
        run_cpp(
            &module.source,
            r#"
int main() {
    for(uint8_t fail=0;fail<2;++fail) {
        uint64_t status=99; catena_fn_overwrite(fail,&status);
        catena_assert(status==fail && test_allocations.empty() && test_free_calls==2*(fail+1));
    }
}"#,
            dialect,
        );
    }
}

#[test]
fn lifetime_branches_rejoin_with_exact_cleanup() {
    use serde_json::json;
    let p = json!({"parameters":[parameter("input", T::Mem), parameter("pick", T::Bool)],
        "outputs":[], "body":{"kind":"seq", "args":[
            {"kind":"ifThenElse", "args":[B::Eq(var("pick"), Box::new(A::Lit(V::Bool(true)))),
                {"kind":"memFree", "args":["input", S::Skip]},
                {"kind":"memAlloc", "args":["scratch", *u(4), S::Skip]}]},
            {"kind":"ret", "args":[]}]}});
    for dialect in [Dialect::Cuda, Dialect::Hip] {
        let module = codegen(&p, "branch_cleanup", dialect).unwrap();
        run_cpp(
            &module.source,
            r#"
int main() {
    for(uint8_t pick=0; pick<2; ++pick) {
        void *input; cudaMalloc(&input,4);
        catena_fn_branch_5fcleanup({static_cast<uint8_t*>(input),4,99},pick);
        catena_assert(test_allocations.empty() && test_free_calls == 2+pick);
    }
}"#,
            dialect,
        );
    }
}

#[test]
fn gpu_restrictions_are_checked_after_loading_general_statements() {
    use serde_json::json;
    let alloc = json!({"kind":"memAlloc", "args":["m",*u(4),S::Skip]});
    let free = json!({"kind":"memFree", "args":["m",S::Skip]});
    let nested = json!({"kind":"parallelFor", "args":["grid",S::Skip,[]]});
    for (body, expected) in [
        (alloc.clone(), "memAlloc requires host execution"),
        (free, "memFree requires host execution"),
        (nested, "nested device launches are not supported"),
    ] {
        let p = json!({"parameters":[],
            "body":{"kind":"seq", "args":[
                S::Call(vec!["grid".into()], "grid.make".into(), vec![*u(1), *u(1)]),
                {"kind":"parallelFor", "args":["grid",body,[]]}]}});
        let error = codegen(&p, "restricted", Dialect::Cuda)
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "expected {expected}, got {error}");
    }
    let p = json!({"parameters":[], "body":{"kind":"whileDo", "args":[B::Lit(true),alloc]}});
    assert!(
        codegen(&p, "restricted_loop", Dialect::Cuda)
            .unwrap_err()
            .to_string()
            .contains("allocation/free inside loops")
    );
}

#[test]
fn launches_in_branches_and_loops_keep_separate_bodies() {
    let cell = || Location {
        memory: "m".into(),
        index: A::Thread(ThreadField::ThreadId),
    };
    let add = |amount: u8| {
        S::ParallelFor(
            "g".into(),
            Box::new(sequence(vec![
                S::Read("byte".into(), cell()),
                S::Write(
                    cell(),
                    Box::new(A::Add(
                        var("byte"),
                        Box::new(A::Lit(V::U8(amount.to_string()))),
                    )),
                ),
            ])),
            vec![],
        )
    };
    let p = program(
        vec![parameter("m", T::Mem), parameter("pick", T::U64)],
        sequence(vec![
            S::Call(vec!["g".into()], "grid.make".into(), vec![*u(1), *u(4)]),
            S::IfThenElse(
                Box::new(B::Eq(var("pick"), u(0))),
                Box::new(add(2)),
                Box::new(add(5)),
            ),
            S::Assign("i".into(), u(0)),
            S::WhileDo(
                Box::new(B::Not(Box::new(B::Eq(var("i"), u(3))))),
                Box::new(sequence(vec![
                    add(1),
                    S::Assign("i".into(), Box::new(A::Add(var("i"), u(1)))),
                ])),
            ),
            S::Ret(vec![*var("m"), *var("i")]),
        ]),
    );
    for dialect in [Dialect::Cuda, Dialect::Hip] {
        let module = codegen(&p, "nested", dialect).unwrap();
        assert_eq!(module.source.matches("__global__ void").count(), 3);
        run_cpp(
            &module.source,
            r#"
int main() {
    for(uint64_t pick=0; pick<2; ++pick) {
        void *ptr; cudaMalloc(&ptr,4); cudaMemset(ptr,0,4);
        catena_memory out{}; uint64_t count=0;
        catena_fn_nested({static_cast<uint8_t*>(ptr),4,99},pick,&out,&count);
        catena_assert(out.data==ptr && out.identity==99 && count==3);
        for(size_t i=0;i<4;++i) catena_assert(out.data[i]==(pick ? 8 : 5));
        cudaFree(out.data);
        catena_assert(test_allocations.empty() && test_free_calls==pick+1);
    }
}"#,
            dialect,
        );
    }
}

#[test]
#[ignore = "requires CATENA_TEST_EXPORT for the runtime tiled-matmul example"]
fn tiled_matmul_runtime_example_matches_reference() {
    check_matmul_example(
        "CATENA_TEST_EXPORT",
        "CatenaLean.RuntimeExamples.TiledMatmul.program",
        true,
    );
}

#[test]
#[ignore = "requires CATENA_TEST_NAIVE_EXPORT for the runtime naive-matmul example"]
fn naive_matmul_runtime_examples_match_reference() {
    check_matmul_example(
        "CATENA_TEST_NAIVE_EXPORT",
        "CatenaLean.RuntimeExamples.NaiveMatmul.program",
        false,
    );
}

fn check_matmul_example(export_variable: &str, program_name: &str, tiled: bool) {
    let bytes = fs::read(std::env::var(export_variable).unwrap()).unwrap();
    let core = catena_lean_core::LeanCore::bundled().unwrap();
    let program = core.load_program(&bytes, program_name).unwrap();
    let p: ast::Program =
        serde_json::from_value(core.inspect_test_program(&program).unwrap()["ast"].clone())
            .unwrap();
    for dialect in [Dialect::Cuda, Dialect::Hip] {
        let module = codegen(&p, "tiled", dialect).unwrap();
        assert_eq!(module.source.matches("__global__ void").count(), 1);
        if !tiled {
            let kernel = module
                .source
                .split("__global__ void")
                .nth(1)
                .unwrap()
                .split("extern \"C\"")
                .next()
                .unwrap();
            assert_eq!(kernel.matches("if (").count(), 1);
            assert!(!kernel.contains("__syncthreads"));
            assert!(!kernel.contains("extern __shared__"));
        }
        let harness = r#"
int main() {
    // Exact tiles; partial rows/columns/reduction; rectangular shapes; tile=1;
    // and tiles larger than the matrices. Exercise wrapping u8 arithmetic.
    const uint64_t shapes[][4] = {
        {2,4,3,2}, {3,5,3,2}, {4,6,8,2}, {4,6,3,2}, {3,5,7,2}, {3,4,4,2}, {4,3,4,2}, {4,4,3,2},
        {2,3,4,1}, {2,3,1,4}, {1,1,1,1}, {3,3,3,2}, {6,3,9,3}
    };
    for(auto &shape : shapes) for(unsigned seed=0;seed<2;++seed) {
        const auto m=shape[0], n=shape[1], k=shape[2], tile=shape[3];
        void *ap,*bp,*cp; cudaMalloc(&ap,m*k); cudaMalloc(&bp,k*n); cudaMalloc(&cp,m*n);
        auto a=static_cast<uint8_t*>(ap), b=static_cast<uint8_t*>(bp);
        std::vector<uint8_t> expected(m*n,0);
        for(size_t i=0;i<m*k;++i) a[i]=uint8_t(i*17+201+seed);
        for(size_t i=0;i<k*n;++i) b[i]=uint8_t(i*13+129+seed);
        for(size_t i=0;i<m;++i) for(size_t j=0;j<n;++j)
            for(size_t q=0;q<k;++q) expected[i*n+j]=uint8_t(expected[i*n+j]+a[i*k+q]*b[q*n+j]);
        cudaMemset(cp,77,m*n);
        uint64_t status=99; catena_memory out{};
        catena_fn_tiled({a,m*k,1},{b,k*n,2},{static_cast<uint8_t*>(cp),m*n,3},m,n,k,tile,&status,&out);
        catena_assert(status==0 && out.data==cp && out.identity==3 && out.bytes==m*n);
        for(size_t i=0;i<m*n;++i) catena_assert(out.data[i]==expected[i]);
        catena_assert(test_allocations.size()==1);
        cudaFree(out.data);
        catena_assert(test_allocations.empty());
    }
    auto reject = [](uint64_t m,uint64_t n,uint64_t k,uint64_t tile,
                     uint64_t asize,uint64_t bsize,uint64_t csize) {
        catena_memory args[3];
        const uint64_t lengths[]={asize,bsize,csize};
        for(unsigned i=0;i<3;++i) {
            void *ptr=nullptr; if(lengths[i]) { cudaMalloc(&ptr,lengths[i]); cudaMemset(ptr,77,lengths[i]); }
            args[i]={static_cast<uint8_t*>(ptr),lengths[i],i+1};
        }
        uint64_t status=99; catena_memory out{};
        catena_fn_tiled(args[0],args[1],args[2],m,n,k,tile,&status,&out);
        catena_assert(status==1 && out.data==args[2].data && out.bytes==args[2].bytes && out.identity==3);
        for(size_t i=0;i<out.bytes;++i) catena_assert(out.data[i]==77);
        if(out.data) cudaFree(out.data);
        catena_assert(test_allocations.empty());
    };
    // Each ABI length is checked, including empty and oversized allocations.
    for(unsigned bad=0;bad<3;++bad) for(int offset : {-1,0,1}) {
        uint64_t lengths[]={12,18,24};
        lengths[bad]=offset==0 ? 0 : lengths[bad]+offset;
        reject(4,6,3,2,lengths[0],lengths[1],lengths[2]);
    }
    // Invalid dimensions are rejected before rounding, multiplication, or division.
    for(unsigned bad=0;bad<4;++bad)
        for(uint64_t value : {uint64_t(0),uint64_t(1)<<31,UINT64_MAX}) {
            uint64_t dims[]={3,3,3,2}; dims[bad]=value;
            reject(dims[0],dims[1],dims[2],dims[3],9,9,9);
        }
    // The highest supported dimension passes the range check, then fails size checks.
    reject((uint64_t(1)<<31)-1,3,3,2,9,9,9);
}
"#;
        run_cpp(&module.source, harness, dialect);
    }
}
