use ocdb_nano::{opencachedb_nano_bench_run as run, opencachedb_nano_workspace_size as size, CReport};
use std::ptr::null;

extern "C" fn clock() -> u64 {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    t.unwrap().as_micros() as u64
}

#[test]
fn runs_and_refuses_bad_arguments() {
    let mut ws = vec![u32::MAX; size() / 4 + 1];
    let p = ws.as_mut_ptr().cast::<std::ffi::c_void>();
    let mut r = CReport::default();
    // SAFETY: the pointers are valid or null as the contract allows.
    unsafe {
        assert_eq!(run(std::ptr::null_mut(), size(), Some(clock), null(), &mut r), -1);
        assert_eq!(run(p, size() - 1, Some(clock), null(), &mut r), -1);
        assert_eq!(run(p.byte_add(1), size(), Some(clock), null(), &mut r), -1);
        assert_eq!(run(p, size(), None, null(), &mut r), -1);
        assert_eq!(run(p, size(), Some(clock), null(), std::ptr::null_mut()), -1);
        assert_eq!(r, CReport::default());
        assert_eq!(run(p, size(), Some(clock), null(), &mut r), 0);
    }
    assert_eq!(
        (r.crc32c_ok, r.learned_ok, r.durable, r.sram_bytes as usize),
        (1, 1, 0, size())
    );
    assert_eq!(size_of::<CReport>(), 28);
}
