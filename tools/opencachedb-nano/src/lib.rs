//! openCacheDB Nano: the hot index and WAL of `opencachedb-hot` and the reranker of `cortex-ltr` ("Ben"), rebuilt for
//! microcontrollers such as the ESP32-C6. No heap, no `unsafe`; every buffer has a fixed size, so the memory budget
//! is checked by the compiler, not at run time.
//!
//! * [`db`]: rows by `(tenant, key)`, written to a [`log::Log`] first
//! * [`ben`]: reranks up to 20 candidates and learns from feedback
//! * [`bench`]: the benchmark the watch shows
#![no_std]
#![forbid(unsafe_code)]

pub mod ben;
pub mod bench;
pub mod crc32c;
pub mod db;
pub mod index;
pub mod log;
mod marks;
pub mod sketch;
mod text;

pub use ben::{Ben, BenError, Candidate, Pool, Update};
pub use db::{Db, DbError, DbMem, Op};
pub use log::{Log, LogError, RamLog};
pub use sketch::Sketch;

/// RAM log of the benchmark and the recovery drill.
pub const RAM_LOG_BYTES: usize = 16 * 1024;

/// Everything the benchmark needs, in one block. All zero bytes are a valid value (the C shim relies on that).
#[repr(C)]
pub struct Workspace {
    pub db: DbMem,
    pub log: [u8; RAM_LOG_BYTES],
    pub ben: Ben,
    pub pool: Pool,
}

impl Workspace {
    pub const fn new() -> Self {
        Self {
            db: DbMem::new(),
            log: [0; RAM_LOG_BYTES],
            ben: Ben::new(),
            pool: Pool::new(),
        }
    }
}

impl Default for Workspace {
    fn default() -> Self {
        Self::new()
    }
}

/// Stack the benchmark task gets on the watch. Part of the budget. `scripts/test-rv32.sh` measures how much of it the
/// ESP32-C6 build really uses.
pub const TASK_STACK_BYTES: usize = 12 * 1024;

// The budget. A change that breaks it does not compile.
const KB: usize = 1024;
const _: () = assert!(size_of::<DbMem>() + RAM_LOG_BYTES <= 128 * KB);
const _: () = assert!(size_of::<Ben>() <= 35 * KB);
const _: () = assert!(size_of::<Ben>() + size_of::<Pool>() <= 48 * KB);
const _: () = assert!(size_of::<Workspace>() + TASK_STACK_BYTES < 200 * KB);
// `malloc` on the ESP32 only promises 4 bytes.
const _: () = assert!(align_of::<Workspace>() <= 4);
