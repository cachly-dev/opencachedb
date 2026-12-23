//! Opfer für die Chaos-Tests: schreibt, löscht und verdichtet, bis die Zeit um ist oder ein SIGKILL kommt.
//!
//! `ocdb-chaos <ziel> <erste paketnummer> <mandanten> <schreiber> <löscher> <millisekunden>`
//!
//! Jede Zeile auf stdout endet mit einem Punkt; fehlt er, war der Prozess vorher tot.
//!
//! ```text
//! O.            geöffnet
//! S <paket>.    wird gleich abgegeben      A <paket>.    bestätigt
//! e <mandant>.  wird gleich gelöscht       E <mandant>.  gelöscht
//! ```
//!
//! Paket `p` gehört Mandant `t<p % mandanten>` und enthält die Zeitstempel `p * ROWS` bis `(p + 1) * ROWS`.
//! Benutzt von `tests/chaos.rs` und `tools/opencachedb/tests/test_chaos.py`.

use std::path::Path;
use std::time::{Duration, Instant};

use opencachedb_ingest::{Config, EventKind, Ingestor, TenantId, UsageEvent};

pub const ROWS: i64 = 40;

pub struct Load {
    pub first: i64,
    pub tenants: i64,
    pub writers: i64,
    pub erasers: i64,
    pub time: Duration,
}

pub fn packet(nr: i64) -> Vec<UsageEvent> {
    let row = |ts_ms| UsageEvent {
        ts_ms,
        event: EventKind::Query,
        query_hash: Some(format!("{ts_ms:016x}")),
        hit: Some(true),
        latency_us: Some(nr as u64),
        cost_tokens: None,
        lesson_row_id: None,
        injected_tokens: None,
        prevented_tokens: None,
        prevented_error: None,
    };
    (nr * ROWS..(nr + 1) * ROWS).map(row).collect()
}

/// Winzige Segmente: WAL-Wechsel, Parquet, Verdichten und Aufräumen laufen ununterbrochen.
pub fn config() -> Config {
    Config {
        queue_batches: 24,
        segment_bytes: 96 << 10,
        flush_interval: Duration::from_millis(15),
        compact_files: 2,
        delete_grace: Duration::from_millis(60),
        ..Config::default()
    }
}

pub fn run(root: &Path, load: &Load) {
    let ing = &Ingestor::open(root, config()).expect("öffnen");
    println!("O.");
    let until = Instant::now() + load.time;
    let tenant = |i: i64| TenantId::new(&format!("t{i}")).unwrap();
    std::thread::scope(|s| {
        for w in 0..load.writers {
            s.spawn(move || {
                for nr in (load.first + w..).step_by(load.writers as usize) {
                    if Instant::now() > until {
                        return;
                    }
                    println!("S {nr}.");
                    let ticket = ing.submit(&tenant(nr % load.tenants), packet(nr)).expect("annehmen");
                    ticket.wait().expect("bestätigen");
                    println!("A {nr}.");
                }
            });
        }
        for w in 0..load.erasers {
            s.spawn(move || {
                let mut i = load.first + w * 31;
                while Instant::now() < until {
                    std::thread::sleep(Duration::from_millis(4));
                    i = (i * 48_271 + 11) % 2_147_483_647;
                    let t = i % load.tenants;
                    println!("e {t}.");
                    ing.erase(&tenant(t)).expect("löschen");
                    println!("E {t}.");
                }
            });
        }
        s.spawn(move || {
            while Instant::now() < until {
                std::thread::sleep(Duration::from_millis(25));
                ing.compact().expect("verdichten");
            }
        });
    });
    assert_eq!(ing.background_error(), None);
}

#[allow(dead_code)] // `tests/chaos.rs` bindet diese Datei als Modul ein.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n = |i: usize| a[i].parse::<i64>().expect("Zahl erwartet");
    let load = Load {
        first: n(2),
        tenants: n(3),
        writers: n(4),
        erasers: n(5),
        time: Duration::from_millis(n(6) as u64),
    };
    run(Path::new(&a[1]), &load);
}
