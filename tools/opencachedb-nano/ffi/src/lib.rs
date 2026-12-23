//! C ABI of `opencachedb-nano`, see `arduino/OpenCacheDBNano/src/opencachedb_nano.h`.
//!
//! This crate exists because the core forbids `unsafe`, and exporting a C symbol already counts as such. Beyond that
//! it only turns pointers into references and calls C functions.
#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::undocumented_unsafe_blocks)]

use core::ffi::c_void;
use opencachedb_nano::{bench, DbError, Log, LogError, Workspace};

// On a desktop the panic handler comes from the standard library.
#[cfg(not(target_os = "none"))]
extern crate std;

#[cfg(target_os = "none")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    extern "C" {
        fn abort() -> !;
    }
    // SAFETY: `abort` of the C library takes nothing and does not return.
    unsafe { abort() }
}

/// `ocdb_nano_flash`. The functions return 0 on success.
#[repr(C)]
pub struct Flash {
    pub ctx: *mut c_void,
    pub size: u32,
    pub read: unsafe extern "C" fn(*mut c_void, u32, *mut u8, u32) -> i32,
    pub write: unsafe extern "C" fn(*mut c_void, u32, *const u8, u32) -> i32,
    pub erase: unsafe extern "C" fn(*mut c_void, u32, u32) -> i32,
}

struct CFlash<'a>(&'a Flash);

fn done(code: i32) -> Result<(), LogError> {
    if code == 0 {
        Ok(())
    } else {
        Err(LogError)
    }
}

impl Log for CFlash<'_> {
    fn size(&self) -> u32 {
        self.0.size
    }
    fn read(&mut self, at: u32, buf: &mut [u8]) -> Result<(), LogError> {
        // SAFETY: the buffer is valid for `len` bytes; the caller of `bench_run` vouches for the function.
        done(unsafe { (self.0.read)(self.0.ctx, at, buf.as_mut_ptr(), buf.len() as u32) })
    }
    fn write(&mut self, at: u32, data: &[u8]) -> Result<(), LogError> {
        // SAFETY: as in `read`.
        done(unsafe { (self.0.write)(self.0.ctx, at, data.as_ptr(), data.len() as u32) })
    }
    fn erase(&mut self, at: u32, len: u32) -> Result<(), LogError> {
        // SAFETY: as in `read`, without a buffer.
        done(unsafe { (self.0.erase)(self.0.ctx, at, len) })
    }
    fn sync(&mut self) -> Result<(), LogError> {
        // Writes to raw flash return when they are done.
        Ok(())
    }
}

/// `ocdb_nano_report`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CReport {
    pub reads_per_s: u32,
    pub writes_per_s: u32,
    pub rerank_us: u32,
    pub online_update_us: u32,
    pub sram_bytes: u32,
    pub rows: u32,
    pub crc32c_ok: u8,
    pub learned_ok: u8,
    pub durable: u8,
    pub reserved: u8,
}

const BAD_ARGUMENT: i32 = -1;

fn code(e: DbError) -> i32 {
    match e {
        DbError::Invalid => -2,
        DbError::IndexFull => -3,
        DbError::LogFull => -4,
        DbError::Log => -5,
        DbError::Unformatted => -6,
        DbError::Corrupt => -7,
    }
}

/// Bytes `opencachedb_nano_bench_run` needs.
#[no_mangle]
pub extern "C" fn opencachedb_nano_workspace_size() -> usize {
    size_of::<Workspace>()
}

/// Runs the benchmark once. Returns 0 or a negative `OCDB_NANO_E*` code.
///
/// # Safety
/// `workspace` is null or valid for `len` bytes that nobody else uses during the call. `now_us` and the functions in
/// `flash` are callable and do not unwind. `flash` is null or valid; its contents are erased. `out` is null or valid.
#[no_mangle]
pub unsafe extern "C" fn opencachedb_nano_bench_run(
    workspace: *mut c_void,
    len: usize,
    now_us: Option<extern "C" fn() -> u64>,
    flash: *const Flash,
    out: *mut CReport,
) -> i32 {
    let ws = workspace.cast::<Workspace>();
    let Some(now) = now_us else { return BAD_ARGUMENT };
    if ws.is_null() || !ws.is_aligned() || len < size_of::<Workspace>() || out.is_null() || !out.is_aligned() {
        return BAD_ARGUMENT;
    }
    // SAFETY: checked for null, alignment and size above. `Workspace` consists of integers and floats, for which zero
    // bytes are valid. Zeroing in place avoids building it on the small stack of the task.
    let ws = unsafe {
        ws.write_bytes(0, 1);
        &mut *ws
    };
    // SAFETY: null or valid according to the contract.
    let mut flash = unsafe { flash.as_ref() }.map(CFlash);
    let log = flash.as_mut().map(|f| f as &mut dyn Log);
    let r = match bench::run(ws, &mut || now(), log) {
        Ok(r) => r,
        Err(e) => return code(e),
    };
    let report = CReport {
        reads_per_s: r.reads_per_s,
        writes_per_s: r.writes_per_s,
        rerank_us: r.rerank_us,
        online_update_us: r.online_update_us,
        sram_bytes: r.sram_bytes,
        rows: r.rows,
        crc32c_ok: r.crc32c_ok.into(),
        learned_ok: r.learned_ok.into(),
        durable: r.durable.into(),
        reserved: 0,
    };
    // SAFETY: checked for null and alignment above.
    unsafe { out.write(report) };
    0
}
