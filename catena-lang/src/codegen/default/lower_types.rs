//! Representation rules for default types. Unknown runtime types are errors.
use super::{CodegenError, values::Obj};
use crate::runtime::ValueKind;
use metacat::tree::Tree;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum CType {
    Bool,
    U32,
    U64,
    F32,
    Fp8E4m3,
    Bf16,
    Bf16x2,
    WmmaBf16x16,
    WmmaF32x8,
    Fp8E4m3x4,
    MmaFp8A,
    MmaFp8B,
    Nvfp4E2m1x8,
    Nvfp4Ue4m3x4,
    Nvfp4Group16,
    MmaNvfp4A,
    MmaNvfp4B,
    MmaBf16A,
    MmaBf16B,
    MmaF32Acc,
    MemOwn,
    MemRef,
    Grid,
    Block,
    Thread,
    Index,
    Global(Box<CType>),
    Shared(Box<CType>),
    Layout(usize),
}

pub(super) fn node(name: &str, children: Vec<Obj>) -> Obj {
    Tree::Node(name.parse().expect("internal type name"), 0, children)
}

pub(super) fn children<'a>(ty: &'a Obj, name: &str) -> Option<&'a [Obj]> {
    match ty {
        Tree::Node(op, 0, args) if op.as_str() == name => Some(args),
        _ => None,
    }
}

pub(super) fn runtime(ty: &Obj) -> Result<Option<CType>, CodegenError> {
    if let Some([inner]) = children(ty, "val") {
        return concrete(inner).map(Some);
    }
    if let Some([_, inner]) = children(ty, ":") {
        return concrete(inner).map(Some);
    }
    if children(ty, "*").is_some() {
        return Err(CodegenError::Type(
            "product must be lowered field by field".into(),
        ));
    }
    Ok(None)
}

pub(super) fn concrete(ty: &Obj) -> Result<CType, CodegenError> {
    let Tree::Node(op, 0, args) = ty else {
        return Err(CodegenError::NoRuntimeRepresentation(ty.clone()));
    };
    let result = match (op.as_str(), args.as_slice()) {
        ("bool", []) => CType::Bool,
        ("u32", []) => CType::U32,
        ("u64", []) => CType::U64,
        ("f32", []) => CType::F32,
        ("fp8.e4m3", []) => CType::Fp8E4m3,
        ("fp8.e4m3x4", []) => CType::Fp8E4m3x4,
        ("mma.m16n8k32.e4m3.a", []) => CType::MmaFp8A,
        ("mma.m16n8k32.e4m3.b", []) => CType::MmaFp8B,
        ("nvfp4.e2m1x8", []) => CType::Nvfp4E2m1x8,
        ("nvfp4.ue4m3x4", []) => CType::Nvfp4Ue4m3x4,
        ("nvfp4.group16", []) => CType::Nvfp4Group16,
        ("mma.m16n8k64.nvfp4.a", []) => CType::MmaNvfp4A,
        ("mma.m16n8k64.nvfp4.b", []) => CType::MmaNvfp4B,
        ("bf16", []) => CType::Bf16,
        ("bf16x2", []) => CType::Bf16x2,
        ("wmma.bf16x16", []) => CType::WmmaBf16x16,
        ("wmma.f32x8", []) => CType::WmmaF32x8,
        ("mma.m16n8k16.bf16.a", []) => CType::MmaBf16A,
        ("mma.m16n8k16.bf16.b", []) => CType::MmaBf16B,
        ("mma.m16n8k16.f32.acc", []) => CType::MmaF32Acc,
        ("mem", [cap]) if children(cap, "cap.own") == Some(&[]) => CType::MemOwn,
        ("mem", [cap]) if children(cap, "cap.ref") == Some(&[]) => CType::MemRef,
        ("stdlib.gpu.geometry.type.Grid", [_, _]) => CType::Grid,
        ("stdlib.gpu.geometry.type.Block", [_, _, _]) => CType::Block,
        ("stdlib.gpu.geometry.type.Thread", [_, _, _, _]) => CType::Thread,
        ("stdlib.gpu.geometry.type.Index", [_]) => CType::Index,
        ("stdlib.gpu.memory.type.Ix" | "stdlib.gpu.memory.type.SlotName", [_]) => CType::U64,
        ("stdlib.gpu.memory.type.Global", [_, element]) => {
            CType::Global(Box::new(concrete(element)?))
        }
        ("stdlib.gpu.memory.type.Shared", [_, _, _, _, _, _, _, _, element]) => {
            CType::Shared(Box::new(concrete(element)?))
        }
        ("stdlib.gpu.memory.type.SharedLayout", [layout])
        | ("stdlib.gpu.memory.type.SharedMemory", [_, _, _, layout]) => {
            CType::Layout(layout_len(layout)?)
        }
        _ => {
            return Err(CodegenError::Type(format!(
                "unsupported default runtime type {ty:?}"
            )));
        }
    };
    Ok(result)
}

fn layout_len(ty: &Obj) -> Result<usize, CodegenError> {
    if children(ty, "list.Nil") == Some(&[]) {
        return Ok(0);
    }
    if let Some([_, tail]) = children(ty, "list.Cons") {
        return Ok(1 + layout_len(tail)?);
    }
    Err(CodegenError::Type(format!(
        "shared layout must have a statically known slot list: {ty:?}"
    )))
}

impl CType {
    pub(super) fn uses_fp8(&self) -> bool {
        match self {
            Self::Fp8E4m3 | Self::Fp8E4m3x4 | Self::MmaFp8A | Self::MmaFp8B => true,
            Self::Global(element) | Self::Shared(element) => element.uses_fp8(),
            _ => false,
        }
    }
    pub(super) fn uses_nvfp4(&self) -> bool {
        match self {
            Self::Nvfp4E2m1x8
            | Self::Nvfp4Ue4m3x4
            | Self::Nvfp4Group16
            | Self::MmaNvfp4A
            | Self::MmaNvfp4B => true,
            Self::Global(element) | Self::Shared(element) => element.uses_nvfp4(),
            _ => false,
        }
    }
    pub(super) fn uses_mma(&self) -> bool {
        match self {
            Self::MmaBf16A
            | Self::MmaBf16B
            | Self::MmaFp8A
            | Self::MmaFp8B
            | Self::MmaNvfp4A
            | Self::MmaNvfp4B
            | Self::MmaF32Acc => true,
            Self::Global(element) | Self::Shared(element) => element.uses_mma(),
            _ => false,
        }
    }
    pub(super) fn uses_bf16(&self) -> bool {
        if self.uses_mma() {
            return true;
        }
        match self {
            Self::Bf16 | Self::Bf16x2 | Self::WmmaBf16x16 | Self::WmmaF32x8 => true,
            Self::Global(element) | Self::Shared(element) => element.uses_bf16(),
            _ => false,
        }
    }
    pub(super) fn c_name(&self) -> String {
        match self {
            Self::Bool => "uint8_t".into(),
            Self::U32 => "uint32_t".into(),
            Self::U64 => "uint64_t".into(),
            Self::F32 => "float".into(),
            Self::Fp8E4m3 => "catena_fp8_e4m3_t".into(),
            Self::Bf16 => "catena_bf16_t".into(),
            Self::Bf16x2 => "catena_bf16x2_t".into(),
            Self::WmmaBf16x16 => "catena_wmma_bf16x16_t".into(),
            Self::WmmaF32x8 => "catena_wmma_f32x8_t".into(),
            Self::Fp8E4m3x4 => "catena_fp8_e4m3x4_t".into(),
            Self::MmaFp8A => "catena_mma_fp8_a_t".into(),
            Self::MmaFp8B => "catena_mma_fp8_b_t".into(),
            Self::Nvfp4E2m1x8 => "catena_nvfp4_e2m1x8_t".into(),
            Self::Nvfp4Ue4m3x4 => "catena_nvfp4_ue4m3x4_t".into(),
            Self::Nvfp4Group16 => "catena_nvfp4_group16_t".into(),
            Self::MmaNvfp4A => "catena_mma_nvfp4_a_t".into(),
            Self::MmaNvfp4B => "catena_mma_nvfp4_b_t".into(),
            Self::MmaBf16A => "catena_mma_bf16_a_t".into(),
            Self::MmaBf16B => "catena_mma_bf16_b_t".into(),
            Self::MmaF32Acc => "catena_mma_f32_acc_t".into(),
            Self::MemOwn => "catena_mem_own_t".into(),
            Self::MemRef => "catena_mem_ref_t".into(),
            Self::Grid => "catena_grid".into(),
            Self::Block => "catena_block".into(),
            Self::Thread => "catena_thread".into(),
            Self::Index => "catena_index".into(),
            Self::Global(t) => format!("catena_global<{}>", t.c_name()),
            Self::Shared(t) => format!("catena_shared_view<{}>", t.c_name()),
            Self::Layout(n) => format!("catena_layout<{n}>"),
        }
    }
    pub(super) fn abi(&self) -> Option<ValueKind> {
        Some(match self {
            Self::Bool => ValueKind::Bool,
            Self::U32 => ValueKind::U32,
            Self::U64 => ValueKind::U64,
            Self::F32 => ValueKind::F32,
            Self::MemOwn => ValueKind::MemOwn,
            Self::MemRef => ValueKind::MemRef,
            _ => return None,
        })
    }
    pub(super) fn numeric(&self) -> bool {
        matches!(self, Self::U32 | Self::U64 | Self::F32 | Self::Bf16)
    }
    pub(super) fn integral(&self) -> bool {
        matches!(self, Self::U32 | Self::U64)
    }
}
