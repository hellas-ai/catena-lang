//! Closure-free GPU instructions and generated function interfaces.
use std::collections::BTreeMap;

use super::lower_types::CType;
use crate::runtime::GeneratedFunction;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Variable {
    pub(super) name: String,
    pub(super) ty: CType,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Instruction {
    Let(Variable, String),
    /// Typed MMA keeps per-kernel specialization independent of C++ expressions.
    WmmaMma {
        result: Variable,
        a: Variable,
        b: Variable,
        accumulator: Variable,
    },
    /// NVIDIA warp MMA; callers must ensure convergence of all 32 lanes.
    NvidiaMma {
        result: Variable,
        a: Variable,
        b: Variable,
        accumulator: Variable,
    },
    Assign(String, String),
    /// Block-wide synchronization, including visibility of shared-memory writes.
    Sync,
    Assert {
        condition: String,
    },
    /// Buffer types distinguish global and shared address spaces.
    Load {
        result: Variable,
        buffer: Variable,
        index: Variable,
    },
    Store {
        buffer: Variable,
        index: Variable,
        value: Variable,
    },
    If {
        condition: String,
        yes: Vec<Instruction>,
        no: Vec<Instruction>,
    },
    Free {
        buffer: Variable,
    },
    For {
        index: String,
        index_type: CType,
        end: String,
        body: Vec<Instruction>,
    },
    Launch {
        kernel: String,
        grid: String,
        shared_bytes: String,
        arguments: Vec<String>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Function {
    pub(super) symbol: String,
    pub(super) inputs: Vec<Variable>,
    pub(super) outputs: Vec<Variable>,
    pub(super) body: Vec<Instruction>,
}

impl Function {
    pub(super) fn uses_emulatable_nvidia_mma(&self) -> bool {
        fn contains(body: &[Instruction]) -> bool {
            body.iter().any(|instruction| match instruction {
                Instruction::NvidiaMma { a, .. } => {
                    matches!(a.ty, CType::MmaBf16A | CType::MmaFp8A)
                }
                Instruction::If { yes, no, .. } => contains(yes) || contains(no),
                Instruction::For { body, .. } => contains(body),
                _ => false,
            })
        }
        contains(&self.body)
    }

    pub(super) fn uses_wmma_mma(&self) -> bool {
        fn contains(body: &[Instruction]) -> bool {
            body.iter().any(|instruction| match instruction {
                Instruction::WmmaMma { .. } => true,
                Instruction::If { yes, no, .. } => contains(yes) || contains(no),
                Instruction::For { body, .. } => contains(body),
                _ => false,
            })
        }
        contains(&self.body)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub(super) struct Modules {
    pub(super) fp8: bool,
    pub(super) bf16: bool,
    pub(super) bf16_dot: bool,
    pub(super) wmma: bool,
    pub(super) nvidia_mma: bool,
    pub(super) nvidia_fp8_mma: bool,
    pub(super) nvidia_nvfp4: bool,
    pub(super) cuda_intrinsics: bool,
    pub(super) functions: BTreeMap<String, Function>,
    pub(super) kernels: BTreeMap<String, Function>,
    pub(super) exports: Vec<GeneratedFunction>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Place {
    Host,
    Device,
}
