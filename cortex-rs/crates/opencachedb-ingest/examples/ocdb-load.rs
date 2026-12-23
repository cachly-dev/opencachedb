//! Lastgeber für `tools/opencachedb/bench/run.py`: liest eine Quelldatei, schreibt sie paketweise
//! über den [`Ingestor`] und gibt die Messwerte als JSON aus.
//!
//! `ocdb-load <ziel> <quelle.parquet> <zeilen je paket> <schreiber> <rows|columns> [pakete je sekunde]`
//!
//! Jeder Schreiber wartet auf seinen Commit, bevor er das nächste Paket schickt. `rows` übergibt
//! einzelne Ereignisse, `columns` fertige Arrow-Spalten. Das Vorbereiten der Quelle liegt vor der
//! Zeitmessung, alles danach darin. Ohne feste Rate wird am Ende verdichtet und getrennt gemessen.

use std::collections::VecDeque;
use std::fs::File;
use std::path::Path;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use arrow_array::cast::AsArray;
use arrow_array::types::{Int64Type, UInt64Type};
use arrow_array::{new_empty_array, Array, RecordBatch};
use opencachedb_ingest::{Config, EventKind, Ingestor, TenantId, UsageEvent};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

type Batch = (TenantId, Load);

enum Load {
    Rows(Vec<UsageEvent>),
    Columns(RecordBatch),
}

fn events(b: &RecordBatch) -> (TenantId, Vec<UsageEvent>) {
    let text = |c: &str| b[c].as_string::<i32>().clone();
    let num = |c: &str| b[c].as_primitive::<UInt64Type>().clone();
    let flag = |c: &str| b[c].as_boolean().clone();
    let (tenants, kinds, hashes) = (text("tenant_id"), text("event"), text("query_hash"));
    let ts = b["ts_ms"].as_primitive::<Int64Type>();
    let (hit, error) = (flag("hit"), flag("prevented_error"));
    let (latency, cost, lesson) = (num("latency_us"), num("cost_tokens"), num("lesson_row_id"));
    let (injected, prevented) = (num("injected_tokens"), num("prevented_tokens"));
    assert!(
        tenants.iter().all(|t| t == Some(tenants.value(0))),
        "Paket mischt Mandanten"
    );
    let opt = |a: &arrow_array::UInt64Array, i| a.is_valid(i).then(|| a.value(i));
    let bit = |a: &arrow_array::BooleanArray, i| a.is_valid(i).then(|| a.value(i));
    let rows = (0..b.num_rows()).map(|i| UsageEvent {
        ts_ms: ts.value(i),
        event: match kinds.value(i) {
            "query" => EventKind::Query,
            "recall" => EventKind::Recall,
            "credit" => EventKind::Credit,
            other => panic!("unbekanntes Ereignis {other}"),
        },
        query_hash: hashes.is_valid(i).then(|| hashes.value(i).to_owned()),
        hit: bit(&hit, i),
        latency_us: opt(&latency, i),
        cost_tokens: opt(&cost, i),
        lesson_row_id: opt(&lesson, i),
        injected_tokens: opt(&injected, i),
        prevented_tokens: opt(&prevented, i),
        prevented_error: bit(&error, i),
    });
    (TenantId::new(tenants.value(0)).unwrap(), rows.collect())
}

/// Ohne `tenant_id` und mit eigenen Puffern: Pakete aus der Quelle teilen sich sonst welche.
fn columns(b: &RecordBatch) -> RecordBatch {
    let own = b.columns()[1..].iter().map(|c| {
        let empty = new_empty_array(c.data_type());
        arrow_select::concat::concat(&[c.as_ref(), empty.as_ref()]).unwrap()
    });
    RecordBatch::try_new(opencachedb_ingest::schema(), own.collect()).unwrap()
}

/// Verbrauchte CPU-Sekunden des Prozesses, alle Threads, User und System.
fn cpu_seconds() -> f64 {
    let s = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let after = s.rsplit(')').next().unwrap_or_default();
    let ticks = |i: usize| {
        after
            .split_whitespace()
            .nth(i)
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.0)
    };
    (ticks(11) + ticks(12)) / 100.0 // USER_HZ ist unter Linux immer 100
}

/// Wert in KiB aus `/proc/self/status`; 0, wo es das nicht gibt.
fn status_kib(field: &str) -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let line = s.lines().find_map(|l| l.strip_prefix(field)?.strip_prefix(':'));
    line.and_then(|l| l.split_whitespace().next()?.parse().ok())
        .unwrap_or(0)
}

/// Vorgaben, bis auf das Commit-Fenster: `OCDB_COMMIT_WINDOW_US` stellt es zum Vergleichen um.
fn config() -> Config {
    let mut cfg = Config::default();
    if let Ok(us) = std::env::var("OCDB_COMMIT_WINDOW_US") {
        cfg.commit_window = Duration::from_micros(us.parse().expect("Mikrosekunden"));
    }
    cfg
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (rows, writers): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let by_columns = match a[4].as_str() {
        "rows" => false,
        "columns" => true,
        other => panic!("unbekannte Art {other}"),
    };
    let rate: Option<f64> = a.get(5).map(|r| r.parse().unwrap());
    let source = ParquetRecordBatchReaderBuilder::try_new(File::open(&a[1]).unwrap()).unwrap();
    let batches: VecDeque<Batch> = source
        .with_batch_size(rows)
        .build()
        .unwrap()
        .map(|b| {
            let b = b.unwrap();
            let (tenant, rows) = events(&b);
            let load = if by_columns {
                Load::Columns(columns(&b))
            } else {
                Load::Rows(rows)
            };
            (tenant, load)
        })
        .collect();
    let (n, before) = (batches.len(), status_kib("VmRSS"));
    let ingestor = Ingestor::open(Path::new(&a[0]), config()).unwrap();
    // Nur der Lastgeber teilt sich hier eine Sperre, für die Reihenfolge der Quelle.
    let todo = Mutex::new((0u32, batches));
    let (start, cpu) = (Instant::now(), cpu_seconds());
    let latencies: Vec<f64> = std::thread::scope(|s| {
        let work = || {
            let mut out = Vec::new();
            loop {
                let (nr, (tenant, load)) = {
                    let mut q = todo.lock().unwrap();
                    let Some(b) = q.1.pop_front() else { return out };
                    q.0 += 1;
                    (q.0 - 1, b)
                };
                // Feste Ankunftszeit: Rückstand zählt zur Latenz, statt zu verschwinden.
                let due = rate.map(|r| start + Duration::from_secs_f64(f64::from(nr) / r));
                if let Some(d) = due {
                    std::thread::sleep(d.saturating_duration_since(Instant::now()));
                }
                let t0 = due.unwrap_or_else(Instant::now);
                let ticket = match load {
                    Load::Rows(rows) => ingestor.submit(&tenant, rows),
                    Load::Columns(rows) => ingestor.submit_columns(&tenant, rows),
                };
                ticket.unwrap().wait().unwrap();
                out.push(t0.elapsed().as_secs_f64() * 1e3);
            }
        };
        let threads: Vec<_> = (0..writers).map(|_| s.spawn(work)).collect();
        threads.into_iter().flat_map(|t| t.join().unwrap()).collect()
    });
    let (seconds, cpu_ingest) = (start.elapsed().as_secs_f64(), cpu_seconds() - cpu);
    if rate.is_none() {
        ingestor.compact().unwrap();
    }
    let settled = start.elapsed().as_secs_f64();
    assert_eq!(ingestor.background_error(), None);
    drop(ingestor);
    assert_eq!(latencies.len(), n);
    let out = serde_json::json!({
        "seconds": seconds, "settled_seconds": settled,
        "cpu_seconds": cpu_ingest, "settled_cpu_seconds": cpu_seconds() - cpu, "latency_ms": latencies,
        "rss_before_kib": before, "rss_peak_kib": status_kib("VmHWM"),
    });
    println!("{out}");
}
