//! Reproduzierbare Latenz- und Recall-Messlaeufe (fester Seed, synthetische Daten).
//!
//! Nur im Release-Build aussagekraeftig:
//!
//! ```text
//! cargo test --release -p cortex-index -- --ignored --nocapture
//! ```
//!
//! Jede Messung laeuft einzeln (ein Thread); vor dem Messen laufen alle
//! Anfragen einmal zum Aufwaermen. Zeiten je Anfrage mit `Instant`
//! (Aufloesung ~20-30 ns, beim Filter deshalb je Stapel von 1000 Abfragen).

use std::hint::black_box;
use std::time::{Duration, Instant};

use cortex_index::vector::{exact_topk, recall};
use cortex_index::{synth, BlockedBloom, Bm25Builder, Bm25Params, Bm25Searcher, GraphBuilder, KindMask};
use cortex_index::{Simd, Strategy, Traversal, TwoStageSearcher, VectorSet, Xor8};

/// Die Messlaeufe duerfen sich nicht gegenseitig die Kerne wegnehmen:
/// `cargo test` startet Tests parallel, jeder Lauf haelt diese Sperre.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn pct(mut v: Vec<Duration>) -> (f64, f64, f64) {
    v.sort_unstable();
    let us = |d: Duration| d.as_secs_f64() * 1e6;
    let p50 = us(v[v.len() / 2]);
    let p99 = us(v[(v.len() * 99 / 100).min(v.len() - 1)]);
    let max = us(*v.last().unwrap());
    (p50, p99, max)
}

#[test]
#[ignore]
fn bm25_100k_docs() {
    let _g = serial();
    const N: usize = 100_000;
    const Q: usize = 2_000;
    let t0 = Instant::now();
    let docs = synth::corpus(42, N, 50_000, 20, 200);
    let mut b = Bm25Builder::new();
    for d in &docs {
        b.add_doc(d);
    }
    let idx = b.build(Bm25Params::default());
    let postings: usize = docs
        .iter()
        .map(|d| {
            let mut d = d.clone();
            d.sort_unstable();
            d.dedup();
            d.len()
        })
        .sum();
    println!(
        "[bm25] {N} Dokumente, avgdl {:.1}, {postings} Postings, {} Bloecke ({} Bitmap), {:.2} Byte/Posting, Bau {:.1} s",
        idx.avgdl(),
        idx.n_blocks(),
        idx.n_bitmap_blocks(),
        idx.postings_bytes() as f64 / postings as f64,
        t0.elapsed().as_secs_f64()
    );
    let qs = synth::queries(43, &docs, Q, 5);
    let mut s = Bm25Searcher::new();
    let (mut a, mut r) = (Vec::new(), Vec::new());
    // Korrektheit: jede Anfrage, jede Strategie gegen den erschoepfenden Lauf, bitgleich.
    let mut ex_t = Vec::with_capacity(Q);
    let mut matched = 0u64;
    for q in &qs {
        let t = Instant::now();
        idx.exhaustive(q, usize::MAX, &mut r);
        ex_t.push(t.elapsed());
        matched += r.len() as u64;
        r.truncate(10);
        for st in [Strategy::Auto, Strategy::Wand, Strategy::Windowed] {
            s.search_with(&idx, q, 10, st, &mut a);
            assert_eq!(a, r, "Abweichung bei {q:?} ({st:?})");
        }
    }
    println!("[bm25] Top-10 bitgleich zum erschoepfenden Lauf: {Q}/{Q} Anfragen, je Strategie Auto/Wand/Windowed");
    println!(
        "[bm25] je Anfrage im Mittel {:.0} Dokumente mit mindestens einem Term",
        matched as f64 / Q as f64
    );
    // Klasse je Anfrage: Anteil df/N des seltensten Terms.
    let min_df: Vec<f32> = qs
        .iter()
        .map(|q| q.iter().map(|&t| idx.df(t)).min().unwrap_or(0) as f32 / N as f32)
        .collect();
    let mut by: Vec<(Strategy, Vec<Duration>, u64)> = Vec::new();
    for st in [Strategy::Wand, Strategy::Windowed, Strategy::Auto] {
        let mut times = Vec::with_capacity(Q);
        let mut eval = 0;
        for q in &qs {
            s.search_with(&idx, q, 10, st, &mut a); // aufwaermen
            let t = Instant::now();
            s.search_with(&idx, black_box(q), 10, st, &mut a);
            times.push(t.elapsed());
            eval += s.last_evaluated;
            black_box(&a);
        }
        by.push((st, times, eval));
    }
    for (lo, hi) in [
        (0.0f32, 0.01f32),
        (0.01, 0.05),
        (0.05, 0.10),
        (0.10, 0.20),
        (0.20, 0.50),
        (0.50, 1.01),
    ] {
        let sel: Vec<usize> = (0..Q).filter(|&i| min_df[i] >= lo && min_df[i] < hi).collect();
        if sel.is_empty() {
            continue;
        }
        let w = pct(sel.iter().map(|&i| by[0].1[i]).collect());
        let d = pct(sel.iter().map(|&i| by[1].1[i]).collect());
        println!(
            "[bm25]   seltenster Term df/N in [{lo:.2}, {hi:.2}): {:>4} Anfragen | WAND p50 {:.1} p99 {:.1} us | Fenster p50 {:.1} p99 {:.1} us",
            sel.len(),
            w.0,
            w.1,
            d.0,
            d.1
        );
    }
    for (st, times, eval) in by {
        let mut worst: Vec<(Duration, usize)> = times.iter().copied().zip(0..).collect();
        worst.sort_unstable_by(|a, b| b.cmp(a));
        let (p50, p99, max) = pct(times);
        println!(
            "[bm25] {st:>8?} Top-10: p50 {p50:.1} us  p99 {p99:.1} us  max {max:.1} us  (im Mittel {:.0} Dokumente voll bewertet)",
            eval as f64 / Q as f64
        );
        if st == Strategy::Auto {
            for &(d, i) in worst.iter().take(3) {
                let dfs: Vec<u32> = qs[i].iter().map(|&t| idx.df(t)).collect();
                println!(
                    "[bm25]   langsamste: {:.0} us, df der Terme {dfs:?}",
                    d.as_secs_f64() * 1e6
                );
            }
        }
    }
    // Zweiter Anfragesatz: nur Inhaltswoerter (df/N < 5 %), wie nach einer
    // Stoppwort-Liste. Dieselben Dokumente, 1 bis 5 verschiedene Terme.
    let mut rng = synth::Rng::new(44);
    let content: Vec<Vec<u32>> = (0..Q)
        .map(|_| loop {
            let d = &docs[rng.below(N as u64) as usize];
            let mut c: Vec<u32> = d
                .iter()
                .copied()
                .filter(|&t| (idx.df(t) as f32) < 0.05 * N as f32)
                .collect();
            c.sort_unstable();
            c.dedup();
            if c.is_empty() {
                continue;
            }
            let want = 1 + rng.below(5) as usize;
            let q: Vec<u32> = (0..want.min(c.len()))
                .map(|_| c[rng.below(c.len() as u64) as usize])
                .collect();
            break q;
        })
        .collect();
    let mut times = Vec::with_capacity(Q);
    for q in &content {
        s.search(&idx, q, 10, &mut a);
        idx.exhaustive(q, 10, &mut r);
        assert_eq!(a, r, "Abweichung bei {q:?}");
        let t = Instant::now();
        s.search(&idx, black_box(q), 10, &mut a);
        times.push(t.elapsed());
    }
    let (p50, p99, max) = pct(times);
    println!(
        "[bm25] Inhaltswort-Anfragen (alle Terme df/N < 5 %, {Q}, bitgleich), Auto: p50 {p50:.1} us  p99 {p99:.1} us  max {max:.1} us"
    );
    let (p50, p99, max) = pct(ex_t);
    println!("[bm25] erschoepfend (Referenz, alloziert): p50 {p50:.1} us  p99 {p99:.1} us  max {max:.1} us");
}

#[test]
#[ignore]
fn vector_84k_two_stage() {
    let _g = serial();
    const N: usize = 84_000;
    const DIM: usize = 384;
    const Q: usize = 1_000;
    println!("[vec] Kerne dieser CPU: {:?}", Simd::detect().level());
    // A: latente Struktur (32 innere Dimensionen), Anfrage = Datenvektor + Rauschen.
    let data = synth::latent_vectors(7, N, DIM, 32, 0.05);
    let qs = synth::perturbed_queries(8, &data, DIM, Q, 0.02);
    vector_run("A latent-32", &data, &qs, DIM);
    // B: 1000 isotrope Cluster (je ~84 Vektoren, fast gleich weit voneinander):
    // schwerer Fall fuer jede Quantisierung, Platz 2..10 sind beinahe Gleichstaende.
    let data = synth::clustered_vectors(7, N, DIM, 1_000, 1.0);
    let qs = synth::perturbed_queries(8, &data, DIM, Q, 0.5);
    vector_run("B Cluster", &data, &qs, DIM);
}

fn vector_run(name: &str, data: &[f32], qs: &[f32], dim: usize) {
    let n = data.len() / dim;
    let q_n = qs.len() / dim;
    let t0 = Instant::now();
    let set = VectorSet::build(dim, data);
    let view = set.view();
    println!(
        "[vec:{name}] {n} x {dim}, {} Byte kodiert ({} Byte/Vektor: 48 Bit-Code + {dim} int8 + 4 Skala), Bau {:.0} ms",
        set.bytes(),
        set.bytes() / n,
        t0.elapsed().as_secs_f64() * 1e3
    );
    let mut truth = Vec::with_capacity(q_n);
    let mut bf_t = Vec::with_capacity(q_n);
    let mut tmp = Vec::new();
    for q in qs.chunks_exact(dim) {
        let t = Instant::now();
        exact_topk(dim, data, q, 10, &mut tmp);
        bf_t.push(t.elapsed());
        truth.push(tmp.clone());
    }
    let (p50, p99, _) = pct(bf_t);
    println!("[vec:{name}] Float32-Brute-Force (Referenz): p50 {p50:.0} us  p99 {p99:.0} us");
    let mut out = Vec::with_capacity(10);
    for c in [256usize, 512, 1024, 2048, 4096, 8192, n] {
        let simds: &[Simd] = if c == 1024 {
            &[Simd::detect(), Simd::portable()]
        } else {
            &[Simd::detect()]
        };
        for &simd in simds {
            let mut s = TwoStageSearcher::with_simd(&view, c, simd);
            let mut rec = 0.0;
            let mut pre = 0.0;
            for (q, t) in qs.chunks_exact(dim).zip(&truth) {
                s.search(&view, q, 10, &mut out);
                rec += recall(&out, t);
                pre += t
                    .iter()
                    .filter(|h| s.last_candidates().binary_search(&h.doc).is_ok())
                    .count() as f64
                    / 10.0;
            }
            let mut times = Vec::with_capacity(q_n);
            for q in qs.chunks_exact(dim) {
                let t = Instant::now();
                s.search(&view, black_box(q), 10, &mut out);
                times.push(t.elapsed());
                black_box(&out);
            }
            let (p50, p99, max) = pct(times);
            let label = if c == n { "alle".to_string() } else { c.to_string() };
            println!(
                "[vec:{name}] C={label:>5} {:>8?}: Recall@10 {:.4} (Stufe 1 behaelt {:.4} der wahren Top-10)  p50 {p50:.1} us  p99 {p99:.1} us  max {max:.1} us",
                simd.level(),
                rec / q_n as f64,
                pre / q_n as f64
            );
        }
    }
}

#[test]
#[ignore]
fn graph_100k_nodes() {
    let _g = serial();
    const N: u32 = 100_000;
    const E: usize = 400_000;
    let mut rng = synth::Rng::new(11);
    let mut b = GraphBuilder::new(N);
    for _ in 0..E {
        let (a, c) = (rng.below(N as u64) as u32, rng.below(N as u64) as u32);
        match rng.below(10) {
            0..=1 => b.add_supersedes(a.max(c), a.min(c), 1.0),
            2 => b.add_contradicts(a, c, 0.8),
            _ => b.add_related(a, c, rng.unit() as f32),
        }
    }
    let t0 = Instant::now();
    let g = b.build();
    println!(
        "[graph] {N} Knoten, {E} Kanten -> {} CSR-Eintraege, {} Byte ({:.1} Byte je Kante inkl. offsets), Bau {:.0} ms",
        g.n_edges(),
        g.bytes(),
        g.bytes() as f64 / E as f64,
        t0.elapsed().as_secs_f64() * 1e3
    );
    let mut t = Traversal::new(&g);
    let mut reached = Vec::new();
    let mut marks = Vec::new();
    let queries: Vec<Vec<u32>> = (0..2_000)
        .map(|_| (0..10).map(|_| rng.below(N as u64) as u32).collect())
        .collect();
    for q in &queries {
        t.two_hop(&g, q, KindMask::ALL, &mut reached);
        t.invalidate(&g, q, &mut marks);
    }
    let mut hop_t = Vec::new();
    let mut inv_t = Vec::new();
    let (mut n_reached, mut n_marks) = (0usize, 0usize);
    for q in &queries {
        let s = Instant::now();
        t.two_hop(&g, black_box(q), KindMask::ALL, &mut reached);
        hop_t.push(s.elapsed());
        n_reached += reached.len();
        let s = Instant::now();
        t.invalidate(&g, black_box(q), &mut marks);
        inv_t.push(s.elapsed());
        n_marks += marks.len();
    }
    let (p50, p99, max) = pct(hop_t);
    println!(
        "[graph] 2-Hop von 10 Saatknoten (alle Arten, im Mittel {:.0} Knoten erreicht): p50 {p50:.1} us  p99 {p99:.1} us  max {max:.1} us",
        n_reached as f64 / queries.len() as f64
    );
    let (p50, p99, max) = pct(inv_t);
    println!(
        "[graph] Invalidierung von 10 Treffern (im Mittel {:.1} markiert): p50 {p50:.2} us  p99 {p99:.2} us  max {max:.2} us",
        n_marks as f64 / queries.len() as f64
    );
}

#[test]
#[ignore]
fn filter_fpr_and_latency() {
    let _g = serial();
    const N: usize = 100_000;
    const PROBES: usize = 10_000_000;
    let mut rng = synth::Rng::new(13);
    let keys: Vec<u64> = (0..N).map(|_| rng.next_u64()).collect();
    let t0 = Instant::now();
    let xf = Xor8::build(&keys);
    let xb = t0.elapsed();
    let mut bf = BlockedBloom::new(N, 10);
    for &k in &keys {
        bf.insert(k);
    }
    assert!(keys.iter().all(|&k| xf.contains(k) && bf.contains(k)), "falsch negativ");
    let probes: Vec<u64> = (0..PROBES).map(|_| rng.next_u64()).collect();
    let xfp = probes.iter().filter(|&&k| xf.contains(k)).count();
    let bfp = probes.iter().filter(|&&k| bf.contains(k)).count();
    println!(
        "[filter] Xor8: {N} Schluessel, {:.2} Bit/Schluessel, Bau {:.1} ms, Falsch-Positiv {xfp}/{PROBES} = {:.3} % (Theorie 0,391 %)",
        xf.bytes() as f64 * 8.0 / N as f64,
        xb.as_secs_f64() * 1e3,
        100.0 * xfp as f64 / PROBES as f64
    );
    println!(
        "[filter] Bloom (512-Bit-Bloecke, K=7): {:.2} Bit/Schluessel, Falsch-Positiv {bfp}/{PROBES} = {:.3} %",
        bf.bytes() as f64 * 8.0 / N as f64,
        100.0 * bfp as f64 / PROBES as f64
    );
    let mut mixed: Vec<u64> = probes[..1_000_000].to_vec();
    for (i, m) in mixed.iter_mut().enumerate() {
        if i % 2 == 0 {
            *m = keys[i % N];
        }
    }
    time_lookups("Xor8 ", &mixed, |k| xf.contains(k));
    time_lookups("Bloom", &mixed, |k| bf.contains(k));
}

fn time_lookups(name: &str, keys: &[u64], f: impl Fn(u64) -> bool) {
    const BATCH: usize = 1_000;
    let mut times = Vec::new();
    for chunk in keys.chunks_exact(BATCH) {
        let s = Instant::now();
        let mut c = 0u32;
        for &k in chunk {
            c += f(black_box(k)) as u32;
        }
        black_box(c);
        times.push(s.elapsed() / BATCH as u32);
    }
    let (p50, p99, _) = pct(times);
    println!(
        "[filter] {name} Abfrage (50 % Treffer, je Stapel von {BATCH} gemittelt): p50 {:.1} ns  p99 {:.1} ns",
        p50 * 1e3,
        p99 * 1e3
    );
}
