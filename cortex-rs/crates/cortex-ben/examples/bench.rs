//! Mikro-Benchmark, ein Thread, 100 Kandidaten je Frage:
//!
//! ```bash
//! cargo run --release -p cortex-ben --example bench
//! RUSTFLAGS="-C target-cpu=x86-64-v3" cargo run --release -p cortex-ben --example bench   # AVX2
//! ```
//!
//! Gemessen wird nur das Bewerten. Kodieren der Frage, Laden der Dokumente und das Gewinnen von
//! Kanten oder Rollen aus Text sind **nicht** enthalten.

use std::hint::black_box;
use std::time::Instant;

use cortex_ben::bradley_terry::{Comparisons, Options};
use cortex_ben::cone::ConeBank;
use cortex_ben::levy::Similarity;
use cortex_ben::path::{Edge, Interval, TypedGraph};
use cortex_ben::pursuit::Evidence;
use cortex_ben::wasserstein::{Projected, Scratch, Slices};
use cortex_ben::{dot, Rng};

const DOCS: usize = 100;
const Q: usize = 12;
const T: usize = 128;
const RUNS: usize = 300;

fn row(name: &str, bytes: usize, mut f: impl FnMut()) {
    (0..20).for_each(|_| f());
    let mut us: Vec<f64> = (0..RUNS)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    us.sort_unstable_by(f64::total_cmp);
    println!(
        "| {name} | {:.1} | {:.1} | {} |",
        us[RUNS / 2],
        us[RUNS * 99 / 100],
        bytes / DOCS
    );
}

fn main() {
    let mut r = Rng(1);
    println!("AVX2 beim Bauen an: {}", cfg!(target_feature = "avx2"));
    println!("{DOCS} Kandidaten, {Q} Fragetoken, {T} Dokumenttoken, {RUNS} Laeufe\n");
    println!("| Baustein | p50 µs | p99 µs | Bytes je Dokument |\n|---|---:|---:|---:|");
    for d in [32, 64] {
        let mut bank = ConeBank::new(d, 0.1).unwrap();
        (0..DOCS).for_each(|_| bank.push(&r.direction(d), 1.0 + 2.0 * r.unit()).unwrap());
        let (q, mut out) = (r.direction(d), Vec::new());
        row(&format!("1 Kegel, d={d}"), bank.bytes(), || {
            bank.score(black_box(&q), 1.5, &mut out).unwrap();
            black_box(&out);
        });
    }
    let edges: Vec<Edge> = (0..2000)
        .map(|_| {
            let from = r.below(100) as i64;
            Edge {
                from: r.below(400) as u32,
                to: r.below(400) as u32,
                rel: r.below(4) as u8,
                weight: -r.unit(),
                valid: Interval::new(from, from + 50),
            }
        })
        .collect();
    let g = TypedGraph::new(400, edges).unwrap();
    let starts: Vec<(u32, f32)> = (0..4).map(|i| (i, 0.0)).collect();
    row("2 Pfade, 400 Knoten, 2000 Kanten, 3 Schritte", g.bytes(), || {
        black_box(g.search(&starts, &[3, 15, 12], Interval::ALWAYS, 16).unwrap());
    });

    let d = 64;
    let tokens = |r: &mut Rng, n: usize| (0..n).flat_map(|_| r.direction(d)).collect::<Vec<f32>>();
    let docs: Vec<Vec<f32>> = (0..DOCS).map(|_| tokens(&mut r, T)).collect();
    let q = tokens(&mut r, Q);
    let slices = Slices::new(d, 32, 1).unwrap();
    let proj: Vec<Projected> = docs.iter().map(|t| slices.document(t).unwrap()).collect();
    let bytes = proj.iter().map(Projected::bytes).sum();
    for stride in [1, 4] {
        let mut s = Scratch::default();
        row(
            &format!("3 Sliced Wasserstein, 32 Richtungen, Schritt {stride}"),
            bytes,
            || {
                let q = slices.query(black_box(&q)).unwrap();
                proj.iter().for_each(|p| {
                    black_box(slices.local(&q, p, stride, &mut s));
                });
            },
        );
    }
    let bytes = docs.iter().map(|t| size_of_val(&t[..])).sum();
    let mut sim = Similarity::default();
    row("Vergleich: MaxSim, d=64, f32", bytes, || {
        docs.iter().for_each(|t| {
            sim.fill(black_box(&q), t, d).unwrap();
            black_box(sim.row_max().sum::<f32>());
        });
    });
    row("4a Lévy-Kern samt MaxSim", bytes, || {
        docs.iter().for_each(|t| {
            sim.fill(black_box(&q), t, d).unwrap();
            black_box(sim.row_max().sum::<f32>());
            sim.sharpen(0.5);
            black_box(sim.order(0, T));
        });
    });
    let support: Vec<f32> = (0..DOCS * Q).map(|_| r.unit() * r.unit()).collect();
    let origins: Vec<u32> = (0..DOCS).map(|i| i as u32 / 2).collect();
    let (weights, prior) = (vec![1.0; Q], vec![0.0; DOCS]);
    row("4b Belegauswahl, Top 10", 4 * DOCS * (Q + 2), || {
        let e = Evidence {
            support: black_box(&support),
            weights: &weights,
            origins: &origins,
            prior: &prior,
        };
        black_box(e.select(10).unwrap());
    });
    // Die ganze Kette, die in `realdata` gewinnt: Kosinus, Kegel, Pfad, Wortdeckung, Auswahl.
    let cls: Vec<Vec<f32>> = (0..DOCS).map(|_| r.direction(384)).collect();
    let q_cls = r.direction(384);
    let mut bank = ConeBank::new(d, 0.1).unwrap();
    (0..DOCS).for_each(|_| bank.push(&r.direction(d), 1.0 + 2.0 * r.unit()).unwrap());
    let (q_dir, mut cones, mut own) = (r.direction(d), Vec::new(), Vec::new());
    let total = docs.iter().map(|t| size_of_val(&t[..])).sum::<usize>() + 4 * 384 * DOCS + bank.bytes() + g.bytes();
    row("**Ganze Kette bis Top 10**", total, || {
        let cos: Vec<f32> = cls.iter().map(|c| dot(black_box(&q_cls), c)).collect();
        bank.score(&q_dir, 1.5, &mut cones).unwrap();
        let mut score: Vec<f32> = cos
            .iter()
            .zip(&cones)
            .map(|(c, k)| 1.0 + c + 0.1 * k.cos_theta)
            .collect();
        for h in g.search(&starts, &[15], Interval::ALWAYS, 16).unwrap().hits {
            if let Some(s) = score.get_mut(h.node as usize) {
                *s += h.score.exp();
            }
        }
        own.clear();
        for t in &docs {
            sim.fill(&q, t, d).unwrap();
            own.extend(sim.row_max().map(|x| x.clamp(0.0, 1.0)));
        }
        let e = Evidence {
            support: &own,
            weights: &weights,
            origins: &origins,
            prior: &score,
        };
        black_box(e.select(10).unwrap());
    });
    let mut c = Comparisons::new(6);
    let feats: Vec<Vec<f32>> = (0..DOCS).map(|_| (0..6).map(|_| r.gauss()).collect()).collect();
    (1..DOCS).for_each(|i| c.beats(&feats[i], &feats[i - 1]).unwrap());
    let cal = c.fit(Options::default()).unwrap();
    row("Kalibrator, 6 Merkmale (nur Anwenden)", 6 * 4 * DOCS, || {
        feats.iter().for_each(|f| {
            black_box(cal.score(black_box(f)));
        });
    });
}
