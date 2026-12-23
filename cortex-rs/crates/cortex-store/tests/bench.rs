//! Reproduzierbarer Benchmark (fester Seed). Nicht Teil des normalen Laufs:
//!
//! ```text
//! cargo test --release -p cortex-store -- --ignored --nocapture
//! ```
//!
//! Misst für 20k, 50k und 84k synthetische Einträge (dim 384, 64 Cluster,
//! 5 % Verdrängungen, 10 % doppelte Nutzlasten): Schreibzeit, Dateigrößen,
//! Kaltstart (Öffnen + Kopfprüfung, getrennt nach Slab und redb), Heap nach
//! dem Öffnen (zählender Global-Allocator), Scan-Latenz p50/p99 (Hamming
//! allein und Hamming + int8-Rescore) und Recall@10 gegen exaktes f32.

#[path = "common/alloc.rs"]
mod alloc;
mod common;

use std::time::{Duration, Instant};

use common::{dot, payload_for, Corpus, Rng, TempDir};
use cortex_store::{Filter, Options, Query, Store, TopK, WriteBatch};

#[global_allocator]
static A: alloc::Counting = alloc::Counting;

const SEED: u64 = 0x00C0_47E7_2026;
const DIM: usize = 384;
const QUERIES: usize = 1000;

fn pct(v: &mut [Duration], p: f64) -> Duration {
    v.sort();
    let i = ((p / 100.0) * (v.len() - 1) as f64).round() as usize;
    v[i]
}

fn us(d: Duration) -> f64 {
    d.as_secs_f64() * 1e6
}

/// Versucht, den Seitencache zu leeren (nur als root mit beschreibbarem /proc).
fn drop_page_cache() -> bool {
    std::fs::write("/proc/sys/vm/drop_caches", "3").is_ok()
}

fn key_for(i: usize) -> String {
    // 5 % der Einträge verdrängen eine frühere Fassung.
    if i % 20 == 19 {
        format!("k{}", i / 3)
    } else {
        format!("k{i}")
    }
}

#[test]
#[ignore = "Benchmark: cargo test --release -p cortex-store -- --ignored --nocapture"]
fn bench_cold_start_footprint_and_scan() {
    let cache_dropped = drop_page_cache();
    println!("\n# cortex-store Benchmark (Seed {SEED:#x}, dim {DIM}, {QUERIES} Anfragen)");
    println!(
        "Seitencache leeren (/proc/sys/vm/drop_caches): {}",
        if cache_dropped { "ja" } else { "nicht möglich" }
    );
    println!(
        "\n| n | Schreiben | redb vor / nach compact (Dauer) | Slab | redb | B/Eintrag | Blobs | Kaltstart Slab | Kaltstart redb | Kaltstart gesamt p50 / max | \
         Kaltstart nach Cache-Leeren | Heap offen | Hamming p50 / p99 | +Rescore p50 / p99 | erste Suche kalt | Recall@10 (100 Kand.) | Rescore 1000 Kand. p50 / p99 | Recall@10 (1000 Kand.) |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for n in [20_000usize, 50_000, 84_000] {
        let t = TempDir::new("bench");
        let corpus = Corpus::new(SEED ^ n as u64, n, DIM, 64);
        let opts = Options::new(DIM as u32);

        // Schreiben in Batches zu 4096.
        let tw = Instant::now();
        {
            let mut s = Store::open(t.path(), opts).unwrap();
            for start in (0..n).step_by(4096) {
                let mut b = WriteBatch::new();
                for (i, v) in corpus.vectors.iter().enumerate().skip(start).take(4096) {
                    b.put(&key_for(i), &payload_for(i), v, i as i64, i as i64);
                }
                s.apply(&b).unwrap();
            }
            s.close().unwrap();
        }
        let write = tw.elapsed();
        let mb = |b: u64| b as f64 / 1e6;
        let redb_before_compact = std::fs::metadata(t.path().join("meta.redb")).unwrap().len();
        let tc = Instant::now();
        {
            let mut s = Store::open(t.path(), opts).unwrap();
            s.compact().unwrap();
            s.close().unwrap();
        }
        let compact = tc.elapsed();

        // Kaltstart: 51-mal öffnen + schließen (Seitencache warm).
        let mut total = Vec::new();
        let mut slab = Vec::new();
        let mut meta = Vec::new();
        for _ in 0..51 {
            let t0 = Instant::now();
            let s = Store::open(t.path(), opts).unwrap();
            total.push(t0.elapsed());
            let ot = s.open_timings();
            assert!(ot.repair.is_none());
            slab.push(ot.slab);
            meta.push(ot.meta);
            drop(s);
        }
        let cold_after_drop = if drop_page_cache() {
            let t0 = Instant::now();
            let s = Store::open(t.path(), opts).unwrap();
            let d = t0.elapsed();
            drop(s);
            Some(d)
        } else {
            None
        };

        // Heap des offenen, ruhenden Mandanten.
        let before = alloc::live();
        let s = Store::open(t.path(), opts).unwrap();
        let heap = alloc::live().saturating_sub(before);
        let st = s.stats().unwrap();
        s.verify().unwrap();
        let raw_unique: u64 = {
            let mut seen = std::collections::HashSet::new();
            (0..n)
                .map(payload_for)
                .filter(|p| seen.insert(p.clone()))
                .map(|p| p.len() as u64)
                .sum()
        };
        println!(
            "n={n}: Nutzlasten eindeutig {} Stück, roh {:.2} MB, abgelegt {:.2} MB (Quote {:.3})",
            st.blobs,
            mb(raw_unique),
            mb(st.blob_bytes),
            st.blob_bytes as f64 / raw_unique as f64
        );

        // Anfragen: gestörte Korpusvektoren.
        let mut r = Rng(SEED ^ 0x51);
        let raw: Vec<Vec<f32>> = (0..QUERIES)
            .map(|_| {
                let base = &corpus.vectors[(r.next_u64() % n as u64) as usize];
                let mut v: Vec<f32> = base.iter().map(|x| x + 0.05 * r.gauss()).collect();
                common::normalize(&mut v);
                v
            })
            .collect();
        let queries: Vec<Query> = raw.iter().map(|v| Query::new(v)).collect();
        let mut cand = TopK::new(100);
        let mut out = TopK::new(10);

        let first_cold = if drop_page_cache() {
            let t0 = Instant::now();
            s.search(&queries[0], Filter::Current, &mut cand, &mut out).unwrap();
            Some(t0.elapsed())
        } else {
            None
        };
        for q in queries.iter().take(20) {
            s.search(q, Filter::Current, &mut cand, &mut out).unwrap(); // Aufwärmen
        }

        let mut ham = Vec::with_capacity(QUERIES);
        let mut full = Vec::with_capacity(QUERIES);
        let a0 = alloc::allocs();
        for q in &queries {
            let t0 = Instant::now();
            s.scan_hamming(q, Filter::Current, &mut cand).unwrap();
            ham.push(t0.elapsed());
        }
        for q in &queries {
            let t0 = Instant::now();
            s.search(q, Filter::Current, &mut cand, &mut out).unwrap();
            full.push(t0.elapsed());
        }
        let scan_allocs = alloc::allocs() - a0;
        assert_eq!(scan_allocs, 0, "Scan allokiert");

        // Recall@10 gegen exaktes f32-Skalarprodukt über alle aktuellen Fassungen (100 Anfragen).
        let current: Vec<bool> = (0..n)
            .map(|i| s.entry(i as u64).unwrap().unwrap().superseded_by.is_none())
            .collect();
        let mut hit = 0usize;
        let mut hit_wide = 0usize;
        let mut cand_wide = TopK::new(1000);
        for (qi, q) in queries.iter().enumerate().take(100) {
            let mut exact: Vec<(f32, usize)> = (0..n)
                .filter(|&i| current[i])
                .map(|i| (dot(&raw[qi], &corpus.vectors[i]), i))
                .collect();
            exact.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let truth: Vec<u64> = exact.iter().take(10).map(|e| e.1 as u64).collect();
            s.search(q, Filter::Current, &mut cand, &mut out).unwrap();
            hit += out.hits().iter().filter(|h| truth.contains(&h.id)).count();
            s.search(q, Filter::Current, &mut cand_wide, &mut out).unwrap();
            hit_wide += out.hits().iter().filter(|h| truth.contains(&h.id)).count();
        }
        let recall = hit as f64 / 1000.0;
        let recall_wide = hit_wide as f64 / 1000.0;
        let mut wide = Vec::with_capacity(QUERIES);
        for q in &queries {
            let t0 = Instant::now();
            s.search(q, Filter::Current, &mut cand_wide, &mut out).unwrap();
            wide.push(t0.elapsed());
        }

        println!(
            "| {n} | {:.2} s | {:.1} / {:.1} MB ({:.2} s) | {:.1} MB | {:.1} MB | {:.0} | {} | {:.0} µs | {:.0} µs | {:.0} / {:.0} µs | {} | {:.1} KB | \
             {:.0} / {:.0} µs | {:.0} / {:.0} µs | {} | {:.3} | {:.0} / {:.0} µs | {:.3} |",
            write.as_secs_f64(),
            mb(redb_before_compact),
            mb(st.meta_bytes),
            compact.as_secs_f64(),
            mb(st.slab_bytes),
            mb(st.meta_bytes),
            (st.slab_bytes + st.meta_bytes) as f64 / n as f64,
            st.blobs,
            us(pct(&mut slab, 50.0)),
            us(pct(&mut meta, 50.0)),
            us(pct(&mut total, 50.0)),
            us(pct(&mut total, 100.0)),
            cold_after_drop.map_or("–".into(), |d| format!("{:.0} µs", us(d))),
            heap as f64 / 1e3,
            us(pct(&mut ham, 50.0)),
            us(pct(&mut ham, 99.0)),
            us(pct(&mut full, 50.0)),
            us(pct(&mut full, 99.0)),
            first_cold.map_or("–".into(), |d| format!("{:.0} µs", us(d))),
            recall,
            us(pct(&mut wide, 50.0)),
            us(pct(&mut wide, 99.0)),
            recall_wide,
        );
    }
}
