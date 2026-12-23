//! Dauerlauf: Speicher, Dateideskriptoren und Leerlauf-CPU dürfen nicht mit der Zahl der Zyklen wachsen. Eigene
//! Datei mit einem einzigen Test, weil sie den ganzen Prozess misst. Lang:
//!
//! ```text
//! OCDB_SOAK_CYCLES=60000 cargo test --release -p opencachedb-ingest --test endurance -- --nocapture
//! ```

mod common;

use std::fs;
use std::time::{Duration, Instant};

use common::*;
use opencachedb_ingest::*;

fn rss_kib() -> u64 {
    let s = fs::read_to_string("/proc/self/status").unwrap();
    let line = s.lines().find_map(|l| l.strip_prefix("VmRSS:")).unwrap();
    line.split_whitespace().next().unwrap().parse().unwrap()
}

fn fds() -> usize {
    fs::read_dir("/proc/self/fd").unwrap().count()
}

/// Verbrauchte CPU-Zeit des Prozesses in Hundertstelsekunden.
fn cpu_ticks() -> u64 {
    let s = fs::read_to_string("/proc/self/stat").unwrap();
    let f: Vec<_> = s.rsplit(')').next().unwrap().split_whitespace().collect();
    f[11].parse::<u64>().unwrap() + f[12].parse::<u64>().unwrap()
}

#[test]
#[cfg(target_os = "linux")]
fn memory_descriptors_and_idle_cpu_stay_flat() {
    idle_costs_nothing_even_if_a_file_cannot_be_deleted();
    cycles_leave_nothing_behind();
}

/// Eine ersetzte Datei, die sich nicht löschen lässt, wird später noch einmal versucht, nicht ununterbrochen.
fn idle_costs_nothing_even_if_a_file_cannot_be_deleted() {
    let t = TempDir::new();
    let cfg = Config {
        delete_grace: Duration::from_millis(1000),
        ..quiet()
    };
    let ing = Ingestor::open(&t.0, cfg).unwrap();
    for i in 0..3 {
        put(&ing, "a", events(i * 10, 10));
        ing.flush().unwrap();
    }
    let old = ing.snapshot(&tenant("a")).files[2].path.clone();
    ing.compact().unwrap();
    // Noch in der Schonfrist wird aus der ersetzten Datei ein Ordner: `unlink` scheitert daran immer.
    fs::remove_file(&old).unwrap();
    fs::create_dir(&old).unwrap();
    std::thread::sleep(Duration::from_millis(1200));
    assert!(ing.background_error().is_some(), "der Fehler muss sichtbar sein");
    let before = cpu_ticks();
    std::thread::sleep(Duration::from_millis(1000));
    let used = cpu_ticks() - before;
    assert!(used < 30, "{used} % CPU im Leerlauf");
    drop(ing);
}

fn cycles_leave_nothing_behind() {
    let cycles = env("OCDB_SOAK_CYCLES", 4000) as i64;
    let t = TempDir::new();
    let cfg = Config {
        segment_bytes: 32 << 10,
        flush_interval: Duration::from_millis(50),
        delete_grace: Duration::from_millis(100),
        ..Config::default()
    };
    let mut ing = Ingestor::open(&t.0, cfg).unwrap();
    let start = Instant::now();
    let mut marks = Vec::new();
    for i in 0..cycles {
        // Ein Mandant, der bleibt, und einer, den es danach nie wieder gibt.
        put(&ing, "stays", events(i * 20, 20));
        let guest = format!("gast-{i}");
        put(&ing, &guest, events(i, 1));
        assert!(ing.snapshot(&tenant("stays")).rows() >= 20);
        ing.erase(&tenant(&guest)).unwrap();
        assert_eq!(ing.snapshot(&tenant(&guest)).rows(), 0);
        let _ = fs::remove_dir_all(t.0.join(&guest)); // Nur damit die Platte nicht voller leerer Ordner liegt.
        if i % 500 == 499 {
            ing.erase(&tenant("stays")).unwrap();
        }
        // Nur während des Aufwärmens: ein Neuöffnen räumt auf und würde ein Leck verdecken.
        if i % 1000 == 999 && i < cycles / 5 {
            drop(ing);
            ing = Ingestor::open(&t.0, cfg).unwrap();
        }
        if (i + 1) % (cycles / 10).max(1) == 0 {
            marks.push((rss_kib(), fds()));
            println!(
                "{:>7} Zyklen  {:>7} KiB RSS  {:>3} FDs  {:.0?}",
                i + 1,
                rss_kib(),
                fds(),
                start.elapsed()
            );
        }
    }
    let (warm, end) = (marks[2], *marks.last().unwrap());
    assert!(end.0 < warm.0 + 16 * 1024, "RSS wächst: {marks:?}");
    assert!(end.1 <= warm.1 + 6, "Dateideskriptoren wachsen: {marks:?}");
}
