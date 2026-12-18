// Golden schema-v1 fixture builders for regression tests only. Not a runtime DSL.
// Owned, lossless executable Catena syntax. No Lean pointers or proof terms.
// Naturals and bit encodings use decimal strings to preserve precision in JSON.
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "args", deny_unknown_fields)]
pub enum ValueType {
    #[serde(rename = "bool")]
    Bool,
    #[serde(rename = "u16")]
    U16,
    #[serde(rename = "u32")]
    U32,
    #[serde(rename = "u8")]
    U8,
    #[serde(rename = "u64")]
    U64,
    #[serde(rename = "f32")]
    F32,
    #[serde(rename = "bf16")]
    Bf16,
    #[serde(rename = "grid")]
    Grid,
    #[serde(rename = "shared")]
    Shared,
    #[serde(rename = "mem")]
    Mem,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "args", deny_unknown_fields)]
pub enum ThreadField {
    #[serde(rename = "threadId")]
    ThreadId,
    #[serde(rename = "blockId")]
    BlockId,
    #[serde(rename = "inBlockThreadId")]
    InBlockThreadId,
    #[serde(rename = "blockCount")]
    BlockCount,
    #[serde(rename = "threadsPerBlock")]
    ThreadsPerBlock,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "args", deny_unknown_fields)]
pub enum Value {
    #[serde(rename = "bool")]
    Bool(bool),
    #[serde(rename = "u16")]
    U16(String),
    #[serde(rename = "u32")]
    U32(String),
    #[serde(rename = "u8")]
    U8(String),
    #[serde(rename = "u64")]
    U64(String),
    #[serde(rename = "f32")]
    F32(String),
    #[serde(rename = "bf16")]
    Bf16(String),
    #[serde(rename = "shared")]
    Shared(String),
    #[serde(rename = "mem")]
    Mem(Mem),
    #[serde(rename = "grid")]
    Grid(Grid),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "args", deny_unknown_fields)]
pub enum AExpr {
    #[serde(rename = "lit")]
    Lit(Value),
    #[serde(rename = "toU64")]
    ToU64(Box<AExpr>),
    #[serde(rename = "memSize")]
    MemSize(Box<AExpr>),
    #[serde(rename = "var")]
    Var(String),
    #[serde(rename = "thread")]
    Thread(ThreadField),
    #[serde(rename = "add")]
    Add(Box<AExpr>, Box<AExpr>),
    #[serde(rename = "sub")]
    Sub(Box<AExpr>, Box<AExpr>),
    #[serde(rename = "mul")]
    Mul(Box<AExpr>, Box<AExpr>),
    #[serde(rename = "div")]
    Div(Box<AExpr>, Box<AExpr>),
    #[serde(rename = "mod")]
    Mod(Box<AExpr>, Box<AExpr>),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "args", deny_unknown_fields)]
pub enum BExpr {
    #[serde(rename = "sameMemory")]
    SameMemory(Box<AExpr>, Box<AExpr>),
    #[serde(rename = "lit")]
    Lit(bool),
    #[serde(rename = "eq")]
    Eq(Box<AExpr>, Box<AExpr>),
    #[serde(rename = "le")]
    Le(Box<AExpr>, Box<AExpr>),
    #[serde(rename = "not")]
    Not(Box<BExpr>),
    #[serde(rename = "and")]
    And(Box<BExpr>, Box<BExpr>),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "args", deny_unknown_fields)]
pub enum Stmt {
    #[serde(rename = "skip")]
    Skip,
    #[serde(rename = "assign")]
    Assign(String, Box<AExpr>),
    #[serde(rename = "read")]
    Read(String, Location),
    #[serde(rename = "write")]
    Write(Location, Box<AExpr>),
    #[serde(rename = "seq")]
    Seq(Box<Stmt>, Box<Stmt>),
    #[serde(rename = "ifThenElse")]
    IfThenElse(Box<BExpr>, Box<Stmt>, Box<Stmt>),
    #[serde(rename = "whileDo")]
    WhileDo(Box<BExpr>, Box<Stmt>),
    #[serde(rename = "call")]
    Call(Vec<String>, String, Vec<AExpr>),
    #[serde(rename = "ret")]
    Ret(Vec<AExpr>),
    #[serde(rename = "barrier")]
    Barrier(String),
    #[serde(rename = "parallelFor")]
    ParallelFor(String, Box<Stmt>, Vec<SharedDecl>),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Program {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outputs: Option<Vec<ValueType>>,
    pub parameters: Vec<Parameter>,
    pub body: Stmt,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Parameter {
    pub name: String,
    pub value_type: ValueType,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Location {
    pub memory: String,
    pub index: AExpr,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SharedDecl {
    pub name: String,
    pub size: AExpr,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mem {
    pub memory: String,
    pub byte_length: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grid {
    pub block_count: String,
    pub threads_per_block: String,
}
