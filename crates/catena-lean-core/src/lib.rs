//! Lean implementation of the shared Catena core interface.
//! Cargo builds and links the native core from the sources in `lean/`.
mod backend;
mod ffi;
pub use backend::LeanCore;
pub const LEAN_VERSION: &str = env!("CATENA_LEAN_VERSION");

/// Trusted environment and identity built alongside this implementation.
pub const TRUSTED_ENVIRONMENT: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/trusted-environment.ndjson"));
pub const MANIFEST: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/manifest.json"));
