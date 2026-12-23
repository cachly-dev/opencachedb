//! Misst [`Ingestor::scan`] an einem fertigen Datenordner: ohne Zone-Maps, mit Zone-Maps, mit Block-Cache.
//!
//! `ocdb-scan <ordner> <mandant> <durchläufe>`
//!
//! „Ohne Zone-Maps“ liest jeden Block und verwirft danach, also dasselbe Ergebnis auf dem Weg davor. Die drei
//! Arten laufen im Wechsel, damit ein Störer alle trifft. Der Ordner wird nur gelesen; der Dateicache des
//! Betriebssystems ist warm.

use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use opencachedb_ingest::{Config, Filter, Ingestor, Metric, Scan, TenantId};

const DAY: i64 = 86_400_000;

fn all() -> Filter {
    Filter {
        ts_ms: i64::MIN..i64::MAX,
        at_least: None,
    }
}

/// Die eigentliche Auswertung: Summe über jede passende Zeile.
fn total(s: &Scan, f: &Filter) -> (usize, u64) {
    let (mut n, mut sum) = (0, 0u64);
    for b in &s.batches {
        let ts = b["ts_ms"].as_primitive::<Int64Type>().values();
        let cost = b["cost_tokens"].as_primitive::<arrow_array::types::UInt64Type>();
        let value = f.at_least.map(|(m, least)| {
            (
                b.column(m as usize).as_primitive::<arrow_array::types::UInt64Type>(),
                least,
            )
        });
        for (i, t) in ts.iter().enumerate() {
            let fits = f.ts_ms.contains(t)
                && value.is_none_or(|(v, least)| !arrow_array::Array::is_null(v, i) && v.value(i) >= least);
            if fits {
                n += 1;
                sum += cost.value(i);
            }
        }
    }
    (n, sum)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (dir, tenant) = (Path::new(&a[0]), TenantId::new(&a[1]).unwrap());
    let runs: usize = a[2].parse().unwrap();
    let cold = Config {
        block_cache_bytes: 0,
        ..Config::default()
    };
    // Nacheinander öffnen geht nicht: der Ordner gehört einem Prozess und einer Instanz. Also zwei Durchgänge.
    let full = Ingestor::open(dir, cold).unwrap().scan(&tenant, &all()).unwrap();
    let last = full
        .batches
        .iter()
        .flat_map(|b| b["ts_ms"].as_primitive::<Int64Type>().values().iter().copied())
        .max();
    let last = last.expect("Mandant ohne Zeilen");
    let mut cost: Vec<u64> = full
        .batches
        .iter()
        .flat_map(|b| {
            b["cost_tokens"]
                .as_primitive::<arrow_array::types::UInt64Type>()
                .iter()
                .flatten()
        })
        .collect();
    cost.sort_unstable();
    let at = |q: f64| cost[(q * (cost.len() - 1) as f64) as usize];
    let filters = [
        (
            "ein Tag",
            Filter {
                ts_ms: last - 3 * DAY..last - 2 * DAY,
                at_least: None,
            },
        ),
        (
            "eine Stunde",
            Filter {
                ts_ms: last - 3 * DAY..last - 3 * DAY + DAY / 24,
                at_least: None,
            },
        ),
        ("alle Zeilen", all()),
        (
            "teuerste 0,1 %",
            Filter {
                ts_ms: i64::MIN..i64::MAX,
                at_least: Some((Metric::CostTokens, at(0.999))),
            },
        ),
        (
            "ein Tag, teuerste 1 %",
            Filter {
                ts_ms: last - 3 * DAY..last - 2 * DAY,
                at_least: Some((Metric::CostTokens, at(0.99))),
            },
        ),
    ];
    let rows = full.rows();
    drop(full);
    let mut out = Vec::new();
    for (cached, names) in [
        (false, ["ohne Zone-Maps", "Zone-Maps"]),
        (true, ["", "Zone-Maps + Cache"]),
    ] {
        let ing = Ingestor::open(dir, if cached { Config::default() } else { cold }).unwrap();
        for (what, f) in &filters {
            let ways: Vec<(&str, Filter)> = [all(), f.clone()]
                .into_iter()
                .zip(names)
                .map(|(f, n)| (n, f))
                .filter(|w| !w.0.is_empty())
                .collect();
            let mut ms = vec![Vec::new(); ways.len()];
            let (mut info, mut answer) = (vec![(0, 0, 0); ways.len()], None);
            for run in 0..=runs {
                for (w, (_, read)) in ways.iter().enumerate() {
                    let t = Instant::now();
                    let s = ing.scan(&tenant, read).unwrap();
                    let got = black_box(total(&s, f));
                    let took = t.elapsed().as_secs_f64() * 1e3;
                    assert_eq!(*answer.get_or_insert(got), got, "{what}: andere Antwort");
                    info[w] = (s.blocks, s.skipped, s.decoded);
                    if run > 0 {
                        ms[w].push(took); // Der erste Durchlauf füllt den Cache.
                    }
                }
            }
            for (w, (name, _)) in ways.iter().enumerate() {
                ms[w].sort_by(f64::total_cmp);
                let q = |p: f64| ms[w][(p * (runs - 1) as f64) as usize];
                let (blocks, skipped, decoded) = info[w];
                out.push(serde_json::json!({
                    "query": what, "path": name, "ms_p50": q(0.5), "ms_p99": q(0.99), "rows": answer.unwrap().0,
                    "sum": answer.unwrap().1, "blocks": blocks, "skipped": skipped, "decoded": decoded,
                }));
            }
        }
    }
    println!(
        "{}",
        serde_json::json!({ "tenant_rows": rows, "runs": runs, "results": out })
    );
}
