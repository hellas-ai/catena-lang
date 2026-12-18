use crate::{Descriptor, Error, Result, Value};
use libffi::middle::{Arg, Cif, CodePtr, Type};
use std::ffi::c_void;

pub(crate) fn ffi_type(kind: &str) -> Result<Type> {
    Ok(match kind {
        "bool" | "u8" => Type::u8(),
        "u16" | "bf16" => Type::u16(),
        "u32" => Type::u32(),
        "u64" => Type::u64(),
        "f32" => Type::f32(),
        "mem" => Type::structure([Type::pointer(), Type::u64(), Type::u64()]),
        _ => return Err(Error::Module(format!("unsupported ABI type: {kind}"))),
    })
}
pub(crate) struct Call {
    pub(crate) code: CodePtr,
    pub(crate) cif: Cif,
}
impl Call {
    pub(crate) unsafe fn invoke(
        &self,
        inputs: &[Slot],
        outputs: &mut [Slot],
        transfer: impl FnOnce(),
    ) {
        let pointers = outputs.iter_mut().map(Slot::pointer).collect::<Vec<_>>();
        let args = inputs
            .iter()
            .map(Slot::arg)
            .chain(pointers.iter().map(Arg::new))
            .collect::<Vec<_>>();
        transfer();
        // SAFETY: caller validated metadata and keeps all typed storage alive.
        unsafe { self.cif.call::<()>(self.code, &args) };
    }
}
// Aligned, non-owning storage, private to the synchronous native call boundary.
pub(crate) enum Slot {
    Bool(u8),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    F32(f32),
    Bf16(u16),
    Mem(Descriptor),
}
impl Slot {
    fn arg(&self) -> Arg<'_> {
        match self {
            Self::Bool(v) | Self::U8(v) => Arg::new(v),
            Self::U16(v) | Self::Bf16(v) => Arg::new(v),
            Self::U32(v) => Arg::new(v),
            Self::U64(v) => Arg::new(v),
            Self::F32(v) => Arg::new(v),
            Self::Mem(v) => Arg::new(v),
        }
    }
    fn pointer(&mut self) -> *mut c_void {
        match self {
            Self::Bool(v) | Self::U8(v) => (v as *mut u8).cast(),
            Self::U16(v) | Self::Bf16(v) => (v as *mut u16).cast(),
            Self::U32(v) => (v as *mut u32).cast(),
            Self::U64(v) => (v as *mut u64).cast(),
            Self::F32(v) => (v as *mut f32).cast(),
            Self::Mem(v) => (v as *mut Descriptor).cast(),
        }
    }
    pub(crate) fn zero(kind: &str) -> Result<Self> {
        Ok(match kind {
            "bool" => Self::Bool(0),
            "u8" => Self::U8(0),
            "u16" => Self::U16(0),
            "u32" => Self::U32(0),
            "u64" => Self::U64(0),
            "f32" => Self::F32(0.0),
            "bf16" => Self::Bf16(0),
            "mem" => Self::Mem(Descriptor::default()),
            _ => return Err(Error::Module("unsupported ABI type".into())),
        })
    }
    pub(crate) fn from_value(v: &Value) -> Self {
        match v {
            Value::Bool(v) => Self::Bool(u8::from(*v)),
            Value::U8(v) => Self::U8(*v),
            Value::U16(v) => Self::U16(*v),
            Value::U32(v) => Self::U32(*v),
            Value::U64(v) => Self::U64(*v),
            Value::F32(v) => Self::F32(f32::from_bits(*v)),
            Value::Bf16(v) => Self::Bf16(*v),
            Value::Mem(v) => Self::Mem(v.0.descriptor),
        }
    }
}
