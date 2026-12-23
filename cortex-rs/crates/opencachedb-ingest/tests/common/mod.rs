//! Gemeinsames für die Tests: Ordner, Ereignisse und unabhängiges Zurücklesen.
#![allow(dead_code)]

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::RecordBatch;
use opencachedb_ingest::*;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

pub struct TempDir(pub PathBuf);

impl TempDir {
    #[allow(clippy::new_without_default)]
    pub fn new() -> TempDir {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ocdb-ingest-{}-{n}", std::process::id()));
        fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn event(ts_ms: i64) -> UsageEvent {
    UsageEvent {
        ts_ms,
        event: EventKind::Query,
        query_hash: Some(format!("{ts_ms:08x}")),
        hit: Some(ts_ms % 2 == 0),
        latency_us: Some(ts_ms as u64 * 3),
        cost_tokens: None,
        lesson_row_id: None,
        injected_tokens: None,
        prevented_tokens: None,
        prevented_error: None,
    }
}

pub fn events(from: i64, n: i64) -> Vec<UsageEvent> {
    (from..from + n).map(event).collect()
}

pub fn tenant(name: &str) -> TenantId {
    TenantId::new(name).unwrap()
}

/// Winzige Segmente und sofortiges Verdichten: alles, was im Hintergrund passiert, passiert ständig.
pub fn churn() -> Config {
    Config {
        segment_bytes: 64 << 10,
        flush_interval: Duration::from_millis(20),
        compact_files: 2,
        ..Config::default()
    }
}

/// Nichts passiert im Hintergrund, bevor der Test es verlangt.
pub fn quiet() -> Config {
    Config {
        flush_interval: Duration::from_secs(3600),
        ..Config::default()
    }
}

pub fn put(ing: &Ingestor, name: &str, e: Vec<UsageEvent>) -> Commit {
    ing.submit(&tenant(name), e).unwrap().wait().unwrap()
}

/// Hält das Schreiben von Parquet nach dem Segment von `last` an, solange es lebt: wo die halbfertigen Dateien
/// hingehören, liegen Ordner. So hängt kein Test davon ab, wie schnell Platte und Kerne sind.
pub struct Stalled(Vec<PathBuf>);

impl Stalled {
    pub fn new(root: &Path, name: &str, last: Commit) -> Stalled {
        let dir = root.join(name).join(TABLE_DIR);
        let blocks = (last.segment + 1..last.segment + 9)
            .map(|nr| dir.join(format!("s{nr:016x}-{nr:016x}.parquet.tmp")))
            .collect::<Vec<_>>();
        blocks.iter().for_each(|b| fs::create_dir_all(b).unwrap());
        Stalled(blocks)
    }
}

impl Drop for Stalled {
    fn drop(&mut self) {
        self.0.iter().for_each(|b| fs::remove_dir(b).unwrap());
    }
}

pub fn every_batch_its_own_segment() -> Config {
    Config {
        segment_bytes: 1,
        ..quiet()
    }
}

/// Liest jede Spalte; eine halbe Datei scheitert hier.
pub fn read(p: &Path) -> Vec<RecordBatch> {
    read_open(File::open(p).unwrap())
}

pub fn read_open(f: File) -> Vec<RecordBatch> {
    let r = ParquetRecordBatchReaderBuilder::try_new(f).unwrap();
    r.build().unwrap().map(|b| b.unwrap()).collect()
}

pub fn times(b: &RecordBatch) -> Vec<i64> {
    b["ts_ms"].as_primitive::<Int64Type>().values().to_vec()
}

/// Zeitstempel aller Zeilen eines Standes, aus Speicher und Dateien.
pub fn all_times(s: &Snapshot) -> Vec<i64> {
    let hot = s.hot.iter().flat_map(|h| times(&h.rows));
    let cold = s.files.iter().flat_map(|f| read(&f.path)).flat_map(|b| times(&b));
    let mut all: Vec<_> = hot.chain(cold).collect();
    all.sort_unstable();
    all
}

pub fn parquet_files(root: &Path, name: &str) -> Vec<PathBuf> {
    let Ok(dir) = fs::read_dir(root.join(name).join(TABLE_DIR)) else {
        return Vec::new();
    };
    dir.map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "parquet"))
        .collect()
}

pub fn segments(root: &Path) -> Vec<PathBuf> {
    let mut v: Vec<_> = fs::read_dir(root.join(WAL_DIR))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "wal"))
        .collect();
    v.sort();
    v
}

/// Inhalt der Marke, Segment und Position.
pub fn durable(root: &Path) -> (Vec<u8>, u64, u64) {
    let b = fs::read(root.join(WAL_DIR).join("durable")).unwrap();
    let at = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
    let (nr, pos) = (at(0), at(8));
    (b, nr, pos)
}

/// Zahl aus der Umgebung, damit derselbe Test im CI kurz und von Hand lange läuft.
pub fn env(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |v| v.parse().expect("Zahl erwartet"))
}

/// Xorshift: wiederholbar über `OCDB_CHAOS_SEED`.
pub struct Rng(pub u64);

impl Rng {
    pub fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}
