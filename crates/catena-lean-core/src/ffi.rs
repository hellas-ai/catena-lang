//! Private Lean runtime thread, calls, and native handle ownership.
use catena_core::Result;
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::HashMap,
    ffi::c_void,
    sync::{OnceLock, mpsc},
    thread,
};

mod sys {
    use super::c_void;
    unsafe extern "C" {
        pub fn catena_initialize() -> i32;
        pub fn catena_request(
            op: *const u8,
            op_len: usize,
            payload: *const u8,
            payload_len: usize,
            first: *mut c_void,
            second: *mut c_void,
            out: *mut *mut c_void,
            bytes: *mut *mut u8,
            len: *mut usize,
        ) -> i32;
        pub fn catena_release(handle: *mut c_void);
        pub fn catena_buffer_free(bytes: *mut u8);
    }
}
type Reply = std::result::Result<(u64, Value), String>;
enum Message {
    Call {
        op: &'static str,
        payload: Vec<u8>,
        first: u64,
        second: u64,
        reply: mpsc::Sender<Reply>,
    },
    Release(u64),
}
static WORKER: OnceLock<std::result::Result<mpsc::Sender<Message>, String>> = OnceLock::new();
fn worker() -> Result<&'static mpsc::Sender<Message>> {
    WORKER
        .get_or_init(|| {
            let (tx, rx) = mpsc::channel();
            let (ready_tx, ready_rx) = mpsc::channel();
            thread::Builder::new()
                .name("catena-lean-core".into())
                .stack_size(32 * 1024 * 1024)
                .spawn(move || {
                    // SAFETY: this is the only thread that initializes/calls the Lean runtime.
                    if unsafe { sys::catena_initialize() } != 0 {
                        let _ = ready_tx.send(Err("Lean core initialization failed".to_owned()));
                        return;
                    }
                    let _ = ready_tx.send(Ok(()));
                    let mut handles: HashMap<u64, *mut c_void> = HashMap::new();
                    let mut next = 1u64;
                    for message in rx {
                        match message {
                            Message::Release(id) => {
                                if let Some(h) = handles.remove(&id) {
                                    unsafe { sys::catena_release(h) };
                                }
                            }
                            Message::Call {
                                op,
                                payload,
                                first,
                                second,
                                reply,
                            } => {
                                let result = (|| {
                                    let get = |id| {
                                        if id == 0 {
                                            Ok(std::ptr::null_mut())
                                        } else {
                                            handles
                                                .get(&id)
                                                .copied()
                                                .ok_or_else(|| "invalid core handle".to_owned())
                                        }
                                    };
                                    let (a, b) = (get(first)?, get(second)?);
                                    let (mut h, mut bytes, mut len) =
                                        (std::ptr::null_mut(), std::ptr::null_mut(), 0);
                                    let status = unsafe {
                                        sys::catena_request(
                                            op.as_ptr(),
                                            op.len(),
                                            payload.as_ptr(),
                                            payload.len(),
                                            a,
                                            b,
                                            &mut h,
                                            &mut bytes,
                                            &mut len,
                                        )
                                    };
                                    if status != 0 {
                                        return Err(format!("Lean FFI failure ({status})"));
                                    }
                                    // The shim owns the buffer until this matching free; no Rust allocator touches it.
                                    let parsed = unsafe {
                                        let mut decoder = serde_json::Deserializer::from_slice(
                                            std::slice::from_raw_parts(bytes, len),
                                        );
                                        decoder.disable_recursion_limit();
                                        Value::deserialize(&mut decoder).and_then(|v| {
                                            decoder.end()?;
                                            Ok(v)
                                        })
                                    };
                                    unsafe { sys::catena_buffer_free(bytes) };
                                    let result = parsed.map_err(|e| e.to_string()).and_then(|v| {
                                        if let Some(e) = v.get("error") {
                                            Err(e.as_str().unwrap_or("core error").to_owned())
                                        } else {
                                            v.get("ok")
                                                .cloned()
                                                .ok_or_else(|| "invalid core response".into())
                                        }
                                    });
                                    match result {
                                        Err(e) => {
                                            unsafe { sys::catena_release(h) };
                                            Err(e)
                                        }
                                        Ok(value) => {
                                            let id = next;
                                            next = next
                                                .checked_add(1)
                                                .ok_or("core handle space exhausted")?;
                                            handles.insert(id, h);
                                            Ok((id, value))
                                        }
                                    }
                                })();
                                if let Err(mpsc::SendError(Ok((id, _)))) = reply.send(result) {
                                    if let Some(h) = handles.remove(&id) {
                                        unsafe { sys::catena_release(h) };
                                    }
                                }
                            }
                        }
                    }
                    for h in handles.into_values() {
                        unsafe { sys::catena_release(h) };
                    }
                })
                .map_err(|e| e.to_string())?;
            ready_rx.recv().map_err(|e| e.to_string())??;
            Ok(tx)
        })
        .as_ref()
        .map_err(|e| e.clone().into())
}
pub(crate) struct Handle(u64);
impl Drop for Handle {
    fn drop(&mut self) {
        if let Ok(tx) = worker() {
            let _ = tx.send(Message::Release(self.0));
        }
    }
}
pub(crate) fn call(
    op: &'static str,
    payload: Vec<u8>,
    first: Option<&Handle>,
    second: Option<&Handle>,
) -> Result<(Handle, Value)> {
    std::str::from_utf8(&payload)?;
    let (reply, rx) = mpsc::channel();
    worker()?.send(Message::Call {
        op,
        payload,
        first: first.map_or(0, |h| h.0),
        second: second.map_or(0, |h| h.0),
        reply,
    })?;
    let (id, v) = rx
        .recv()?
        .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    Ok((Handle(id), v))
}
pub(crate) fn json_call(
    op: &'static str,
    value: Value,
    first: Option<&Handle>,
    second: Option<&Handle>,
) -> Result<(Handle, Value)> {
    call(op, serde_json::to_vec(&value)?, first, second)
}

pub(crate) fn initialize() -> Result<()> {
    worker()?;
    Ok(())
}
#[cfg(test)]
mod verification_boundary_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn intermediate_and_trusted_environment_operations_are_not_exposed() {
        for operation in [
            "check_proofs",
            "check_admissibility",
            "load_export",
            "initialize_trusted_environment",
        ] {
            let error = json_call(operation, json!({}), None, None)
                .err()
                .unwrap()
                .to_string();
            assert!(error.contains("unknown core operation"), "{error}");
        }
    }
}
