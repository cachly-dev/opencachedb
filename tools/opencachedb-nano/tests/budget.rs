use opencachedb_nano::{bench, Ben, DbMem, Pool, Workspace, RAM_LOG_BYTES, TASK_STACK_BYTES};
use std::time::Instant;

/// The same limits are checked at compile time in `lib.rs`. Here they show up with numbers (`--nocapture`).
#[test]
fn sram_budget() {
    let (db, ben, pool) = (size_of::<DbMem>(), size_of::<Ben>(), size_of::<Pool>());
    let all = size_of::<Workspace>();
    println!("db {db} + log {RAM_LOG_BYTES}, ben {ben} + pool {pool}, all {all}, stack {TASK_STACK_BYTES}");
    assert!(db + RAM_LOG_BYTES <= 128 * 1024);
    assert!(ben <= 35 * 1024 && ben + pool <= 48 * 1024);
    assert_eq!(all, db + RAM_LOG_BYTES + ben + pool);
    assert!(all + TASK_STACK_BYTES < 200_000);
}

#[test]
fn the_benchmark_checks_itself() {
    let mut ws = Box::new(Workspace::new());
    let start = Instant::now();
    let r = bench::run(&mut ws, &mut || start.elapsed().as_micros() as u64, None).unwrap();
    println!("{r:?}");
    assert!(r.crc32c_ok && r.learned_ok && !r.durable);
    assert!(r.rows > 2000 && r.reads_per_s > 0 && r.writes_per_s > 0);
    assert!(r.rerank_us > 0 && r.online_update_us > 0);
}

#[test]
fn a_clock_that_stands_still_does_not_hang() {
    let mut ws = Box::new(Workspace::new());
    let r = bench::run(&mut ws, &mut || 0, None).unwrap();
    assert_eq!((r.reads_per_s, r.rerank_us), (0, 0));
}
