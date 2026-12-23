//! Gemeinsames der Tests.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::types::{Int64Type, UInt64Type};
use opencachedb_hot::*;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new() -> TempDir {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ocdb-hot-{}-{n}", std::process::id()));
        fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
    /// Pakete ab zwei Zeilen werden gleich eine Datei, kleinere gehen ins WAL: beide Wege sind dabei.
    pub fn open(&self) -> HotStore {
        let cfg = Config {
            max_wal_rows: 1,
            always_wal_rows: 1,
            ..Config::default()
        };
        HotStore::open(&self.0, cfg).unwrap()
    }
    pub fn wal(&self) -> Vec<PathBuf> {
        let mut v: Vec<_> = fs::read_dir(self.0.join(WAL_DIR))
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        v.sort();
        v
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn t(name: &str) -> TenantId {
    TenantId::new(name).unwrap()
}

pub fn event(n: i64) -> UsageEvent {
    UsageEvent {
        ts_ms: n,
        event: EventKind::Query,
        query_hash: Some(format!("{n:08x}")),
        hit: Some(n % 2 == 0),
        latency_us: Some(n as u64 * 3),
        cost_tokens: None,
        lesson_row_id: None,
        injected_tokens: None,
        prevented_tokens: None,
        prevented_error: None,
    }
}

pub fn records(keys: impl Iterator<Item = i64>, n: i64) -> Vec<Record> {
    keys.map(|k| Record {
        id: format!("k{k}"),
        event: event(n),
    })
    .collect()
}

pub fn files(root: &Path, tenant: &str) -> Vec<PathBuf> {
    let Ok(dir) = fs::read_dir(root.join(tenant).join(TABLE_DIR)) else {
        return Vec::new();
    };
    dir.map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "parquet"))
        .collect()
}

/// Der Stand, den eine Auswertung aus den Dateien liest: nur ab dem verdichteten Stand, je Schlüssel
/// die höchste `seq`, ohne Tombstones. Dieselbe Regel wie die View in `scope.py`.
pub fn analytics(root: &Path, tenant: &str) -> BTreeMap<String, i64> {
    let all = files(root, tenant);
    let part = |p: &Path| {
        let n = p.file_name().unwrap().to_str().unwrap().to_owned();
        let mut s = n.split('-');
        (s.next().unwrap().to_owned(), s.next().unwrap().parse::<u64>().unwrap())
    };
    let base = all.iter().map(|p| part(p)).filter(|p| p.0 == "c").map(|p| p.1).max();
    let mut newest: BTreeMap<String, (u64, Option<i64>)> = BTreeMap::new();
    for p in all {
        let (kind, seq) = part(&p);
        if base.is_some_and(|b| seq < b || seq == b && kind != "c") {
            continue;
        }
        let r = ParquetRecordBatchReaderBuilder::try_new(File::open(&p).unwrap()).unwrap();
        for b in r.build().unwrap() {
            let b = b.unwrap();
            for i in 0..b.num_rows() {
                assert_eq!(b["tenant_id"].as_string::<i32>().value(i), tenant);
                let seq = b["seq"].as_primitive::<UInt64Type>().value(i);
                let gone = b["deleted"].as_boolean().value(i);
                let v = (!gone).then(|| b["ts_ms"].as_primitive::<Int64Type>().value(i));
                let slot = newest
                    .entry(b["record_id"].as_string::<i32>().value(i).to_owned())
                    .or_insert((seq, v));
                if slot.0 <= seq {
                    *slot = (seq, v);
                }
            }
        }
    }
    newest.into_iter().filter_map(|(k, (_, v))| Some((k, v?))).collect()
}
