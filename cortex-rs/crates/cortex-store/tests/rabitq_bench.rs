//! Messläufe zu RaBitQ und Brain-Deskriptoren (fester Seed), nicht Teil des normalen Laufs:
//!
//! ```text
//! cargo test --release -p cortex-store --test rabitq_bench -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Echte Embeddings statt nur synthetischer: `CORTEX_F32_FILE=<Datei>` (rohe f32, Little-Endian,
//! zeilenweise) und `CORTEX_F32_DIM=<dim>`. Die letzten 200 Zeilen dienen als Anfragen.

mod common;

use std::time::{Duration, Instant};

use common::{dot, normalize, vector_for, Corpus, Rng, TempDir};
use cortex_store::rabitq::{bytes_per_vector, Frame, RabitqBlocks, Rotation};
use cortex_store::{
    kernel_name, BrainTable, CgroupMemory, Filter, Hit, Options, Query, RabitqParams, RabitqQuery, RabitqScratch,
    Store, TopK, WriteBatch,
};

const K: usize = 20;
const QUERIES: usize = 200;
const SEEDS: u64 = 5;

struct Data {
    name: &'static str,
    base: Vec<Vec<f32>>,
    queries: Vec<Vec<f32>>,
}

fn perturbed(base: &[Vec<f32>], noise: f32) -> Vec<Vec<f32>> {
    let mut r = Rng(77);
    (0..QUERIES)
        .map(|_| {
            let b = &base[(r.next_u64() % base.len() as u64) as usize];
            let mut v: Vec<f32> = b
                .iter()
                .map(|x| x + noise * r.gauss() / (b.len() as f32).sqrt())
                .collect();
            normalize(&mut v);
            v
        })
        .collect()
}

/// Latente Struktur: 32 Faktoren, gemischt auf `dim` Dimensionen, plus Rauschen.
/// `skew`: die Energie sitzt fast ganz im ersten 128er-Block.
fn latent(n: usize, dim: usize, skew: bool) -> Vec<Vec<f32>> {
    let mut r = Rng(1234);
    let mix: Vec<Vec<f32>> = (0..32).map(|_| (0..dim).map(|_| r.gauss()).collect()).collect();
    (0..n)
        .map(|_| {
            let z: Vec<f32> = (0..32).map(|_| r.gauss()).collect();
            let mut v: Vec<f32> = (0..dim)
                .map(|j| {
                    let s: f32 = z.iter().zip(&mix).map(|(a, m)| a * m[j]).sum();
                    let w = if skew && j >= 128 { 0.05 } else { 1.0 };
                    w * (s + 2.0 * r.gauss())
                })
                .collect();
            normalize(&mut v);
            v
        })
        .collect()
}

/// Höchstens `max` Zeilen aus der Datei; synthetische Sätze haben 20 000.
fn datasets(max: usize) -> Vec<Data> {
    let n = 20_000;
    let mut out = Vec::new();
    for (name, base) in [
        ("latent", latent(n, 384, false)),
        ("schief (Block 1)", latent(n, 384, true)),
        ("isotrope Cluster", Corpus::new(9, n, 384, 64).vectors),
    ] {
        let queries = perturbed(&base, 0.5);
        out.push(Data { name, base, queries });
    }
    if let Ok(path) = std::env::var("CORTEX_F32_FILE") {
        let dim: usize = std::env::var("CORTEX_F32_DIM").unwrap().parse().unwrap();
        let raw = std::fs::read(path).unwrap();
        let mut base: Vec<Vec<f32>> = raw
            .chunks_exact(4 * dim)
            .map(|r| {
                r.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            })
            .collect();
        let queries = base.split_off(base.len() - QUERIES);
        base.truncate(max);
        out.push(Data {
            name: "echt (Datei)",
            base,
            queries,
        });
    }
    out
}

fn top(scores: impl Iterator<Item = f32>, k: usize) -> Vec<u64> {
    let mut t = TopK::new(k);
    scores
        .enumerate()
        .for_each(|(i, score)| t.push(Hit { id: i as u64, score }));
    t.hits().iter().map(|h| h.id).collect()
}

/// Mittel und Standardabweichung.
fn stats(v: &[f64]) -> (f64, f64) {
    let m = v.iter().sum::<f64>() / v.len() as f64;
    let s = v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len().max(2) - 1) as f64;
    (m, s.sqrt())
}

/// int8 auf den ersten `take` Koordinaten nach der Rotation: gleiches Budget wie RaBitQ.
fn int8_rows(rows: &[Vec<f32>], take: usize) -> Vec<(Vec<i8>, f32)> {
    rows.iter()
        .map(|v| {
            let v = &v[..take];
            let s = v.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-30) / 127.0;
            (v.iter().map(|x| (x / s).round() as i8).collect(), s)
        })
        .collect()
}

fn int8_dot(a: &(Vec<i8>, f32), b: &(Vec<i8>, f32)) -> f32 {
    let s: i32 = a.0.iter().zip(&b.0).map(|(x, y)| i32::from(*x) * i32::from(*y)).sum();
    s as f32 * a.1 * b.1
}

/// (Recall@20 der Codes allein, Recall@20 mit 200 exakt verfeinerten Kandidaten, Streuung des
/// Schätzfehlers, Anteil über der Schranke bei eps 1,9 und 3).
type Quality = [f64; 5];

fn quality(d: &Data, truth: &[Vec<u64>], score: impl Fn(usize) -> (Vec<f32>, Option<[Vec<f32>; 2]>)) -> Quality {
    let mut bounded = false;
    let (mut raw, mut refined, mut var, mut miss, mut cells) = (0usize, 0usize, 0.0f64, [0usize; 2], 0usize);
    for (qi, q) in d.queries.iter().enumerate() {
        let (est, ub) = score(qi);
        bounded = ub.is_some();
        let hits = |ids: &[u64]| ids.iter().filter(|i| truth[qi].contains(i)).count();
        let cand = top(est.iter().copied(), 200);
        raw += hits(&cand[..K]);
        let mut t = TopK::new(K);
        for &id in &cand {
            t.push(Hit {
                id,
                score: dot(q, &d.base[id as usize]),
            });
        }
        refined += hits(&t.hits().iter().map(|h| h.id).collect::<Vec<_>>());
        for (i, x) in d.base.iter().enumerate().step_by(7) {
            let want = dot(q, x);
            var += f64::from(est[i] - want).powi(2);
            if let Some(u) = &ub {
                (0..2).for_each(|e| miss[e] += usize::from(want > u[e][i] + 1e-5));
            }
            cells += 1;
        }
    }
    let all = (d.queries.len() * K) as f64;
    [
        raw as f64 / all,
        refined as f64 / all,
        (var / cells as f64).sqrt(),
        // Ohne Schranke (int8) gibt es nichts zu zählen.
        if bounded {
            miss[0] as f64 / cells as f64
        } else {
            f64::NAN
        },
        if bounded {
            miss[1] as f64 / cells as f64
        } else {
            f64::NAN
        },
    ]
}

fn report(data: &str, name: &str, bytes: u64, runs: &[Quality]) {
    let col = |i: usize| stats(&runs.iter().map(|r| r[i]).collect::<Vec<_>>());
    let (r, rs) = col(0);
    let (f, fs) = col(1);
    let (e, _) = col(2);
    println!(
        "| {data} | {name} | {bytes} | {r:.3} ± {rs:.3} | {f:.3} ± {fs:.3} | {e:.4} | {:.2} % / {:.2} % |",
        100.0 * col(3).0,
        100.0 * col(4).0
    );
}

#[test]
#[ignore = "Messlauf"]
fn quality_rotation_versus_int8_at_equal_ram() {
    println!("\n| Daten | Verfahren | B/Vektor | Recall@20 nur Codes | Recall@20, 200 verfeinert | Streuung Schätzfehler | über Schranke eps 1,9 / 3 |");
    println!("|---|---|---:|---:|---:|---:|---:|");
    for d in datasets(20_000) {
        let dim = d.base[0].len();
        let budget = bytes_per_vector(dim as u32);
        let truth: Vec<Vec<u64>> = d
            .queries
            .iter()
            .map(|q| top(d.base.iter().map(|x| dot(q, x)), K))
            .collect();
        let (d, truth) = (&d, &truth);
        let mean: Vec<f32> = (0..dim)
            .map(|j| (d.base.iter().map(|v| f64::from(v[j])).sum::<f64>() / d.base.len() as f64) as f32)
            .collect();
        let mean = &mean;
        type Make = fn(u32, u64) -> cortex_store::Result<Rotation>;
        // (Name, Rotation, Schwerpunkt, Startwerte)
        let kinds: [(&str, Make, bool, u64); 7] = [
            ("ohne Rotation", |d, _| Rotation::identity(d), false, 1),
            (
                "Block-Hadamard, 1 Runde",
                |d, s| Rotation::hadamard(d, 1, s),
                false,
                SEEDS,
            ),
            (
                "Block-Hadamard, 2 Runden",
                |d, s| Rotation::hadamard(d, 2, s),
                false,
                SEEDS,
            ),
            (
                "Block-Hadamard, 3 Runden",
                |d, s| Rotation::hadamard(d, 3, s),
                false,
                SEEDS,
            ),
            ("dichte Orthogonalmatrix", Rotation::dense, false, SEEDS),
            (
                "**3 Runden + Schwerpunkt (Index)**",
                |d, s| Rotation::hadamard(d, 3, s),
                true,
                SEEDS,
            ),
            ("dicht + Schwerpunkt", Rotation::dense, true, SEEDS),
        ];
        let run = |make: Make, center: bool, seed: u64| {
            let rot = make(dim as u32, seed).unwrap();
            let rot = if center {
                Frame::centered(rot, mean).unwrap()
            } else {
                Frame::plain(rot)
            };
            let set = RabitqBlocks::build(&rot, d.base.iter().map(Vec::as_slice)).unwrap();
            quality(d, truth, |qi| {
                let q = RabitqQuery::new(&rot, &d.queries[qi]).unwrap();
                let (mut est, mut a, mut b) = (Vec::new(), Vec::new(), Vec::new());
                set.estimate(&q, 1.9, &mut est, &mut a).unwrap();
                set.estimate(&q, 3.0, &mut est, &mut b).unwrap();
                (est, Some([a, b]))
            })
        };
        // Gleiches Budget: (budget - 4) int8-Werte + f32-Skala, hochgerechnet auf alle Dimensionen.
        let equal = |seed: u64| {
            let rot = Rotation::hadamard(dim as u32, 3, seed).unwrap();
            let less = |v: &Vec<f32>| v.iter().zip(mean).map(|(x, m)| x - m).collect::<Vec<f32>>();
            let turn = |v: &[f32]| rot.rotate(v).unwrap();
            let rows: Vec<Vec<f32>> = d.base.iter().map(|v| turn(&less(v))).collect();
            let qs: Vec<Vec<f32>> = d.queries.iter().map(|v| turn(v)).collect();
            let take = budget as usize - 4;
            let (b, q) = (int8_rows(&rows, take), int8_rows(&qs, take));
            let up = rot.code_dim() as f32 / take as f32;
            quality(d, truth, |qi| {
                (
                    b.iter()
                        .map(|x| dot(mean, &d.queries[qi]) + up * int8_dot(x, &q[qi]))
                        .collect(),
                    None,
                )
            })
        };
        std::thread::scope(|s| {
            // Höchstens ein Verfahren je Kern gleichzeitig: Seeds parallel, Verfahren nacheinander.
            for (name, make, center, seeds) in kinds {
                let h: Vec<_> = (0..seeds)
                    .map(|i| s.spawn(move || run(make, center, 100 + i)))
                    .collect();
                report(
                    d.name,
                    name,
                    budget,
                    &h.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>(),
                );
            }
            let h: Vec<_> = (0..SEEDS).map(|i| s.spawn(move || equal(100 + i))).collect();
            report(
                d.name,
                "int8, gleiches Budget, zentriert",
                budget,
                &h.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>(),
            );
        });
        let (b, q) = (int8_rows(&d.base, dim), int8_rows(&d.queries, dim));
        let full = quality(d, truth, |qi| (b.iter().map(|x| int8_dot(x, &q[qi])).collect(), None));
        report(d.name, "int8, voll", dim as u64 + 4, &[full]);
    }
}

fn pct(v: &mut [Duration], p: f64) -> f64 {
    v.sort();
    v[((p / 100.0) * (v.len() - 1) as f64).round() as usize].as_secs_f64() * 1e6
}

fn timed(mut f: impl FnMut(usize), runs: usize) -> (f64, f64) {
    (0..20).for_each(&mut f);
    let mut t: Vec<Duration> = (0..runs)
        .map(|i| {
            let t = Instant::now();
            f(i % QUERIES);
            t.elapsed()
        })
        .collect();
    (pct(&mut t, 50.0), pct(&mut t, 99.0))
}

fn throughput(name: &str, base: &[Vec<f32>], queries: &[Vec<f32>]) {
    let (n, dim) = (base.len(), base[0].len());
    let t = TempDir::new("rbq-bench");
    let mut s = Store::open(t.path(), Options::new(dim as u32)).unwrap();
    for (c, chunk) in base.chunks(4096).enumerate() {
        let mut b = WriteBatch::new();
        for (i, v) in chunk.iter().enumerate() {
            b.put(&format!("k{}", c * 4096 + i), b"x", v, 0, 0);
        }
        s.apply(&b).unwrap();
    }
    let tb = Instant::now();
    s.build_rabitq().unwrap();
    let build = tb.elapsed();
    let file = std::fs::metadata(t.path().join("vectors.rbq")).unwrap().len();
    let truth: Vec<Vec<u64>> = queries.iter().map(|q| top(base.iter().map(|x| dot(q, x)), K)).collect();
    let q8: Vec<Query> = queries.iter().map(|q| Query::new(q)).collect();
    let rq: Vec<RabitqQuery> = queries.iter().map(|q| s.rabitq_query(q).unwrap()).collect();
    println!(
        "\n{name}: {n} x {dim}, Datei {:.2} MB, Bau {:.2} s, Kern {}",
        file as f64 / 1e6,
        build.as_secs_f64(),
        kernel_name()
    );
    println!("| Suche (k = 20) | p50 µs | p99 µs | Recall@20 | int8-Zeilen gelesen |");
    println!("|---|---:|---:|---:|---:|");
    let recall = |ids: &dyn Fn(usize) -> Vec<u64>| {
        let h: usize = (0..queries.len())
            .map(|i| ids(i).iter().filter(|x| truth[i].contains(x)).count())
            .sum();
        h as f64 / (queries.len() * K) as f64
    };
    let ids = |t: &TopK| t.hits().iter().map(|h| h.id).collect::<Vec<_>>();

    for c in [200usize, 1000] {
        let (mut cand, mut out) = (TopK::new(c), TopK::new(K));
        let (p50, p99) = timed(|i| s.search(&q8[i], Filter::Current, &mut cand, &mut out).unwrap(), 200);
        let r = recall(&|i| {
            let (mut cand, mut out) = (TopK::new(c), TopK::new(K));
            s.search(&q8[i], Filter::Current, &mut cand, &mut out).unwrap();
            ids(&out)
        });
        println!("| Hamming + int8, C = {c} (bisher) | {p50:.0} | {p99:.0} | {r:.3} | {c} |");
    }
    for eps in [1.9f32, 3.0] {
        let p = RabitqParams {
            eps,
            ..RabitqParams::default()
        };
        let (mut sc, mut out) = (RabitqScratch::default(), TopK::new(K));
        let (p50, p99) = timed(
            |i| {
                s.search_rabitq(&rq[i], Filter::Current, p, &mut sc, &mut out).unwrap();
            },
            400,
        );
        let (mut refined, mut cut, mut hit) = (0u64, 0usize, 0usize);
        for i in 0..queries.len() {
            let st = s.search_rabitq(&rq[i], Filter::Current, p, &mut sc, &mut out).unwrap();
            refined += st.refined;
            cut += usize::from(st.truncated);
            hit += ids(&out).iter().filter(|x| truth[i].contains(x)).count();
        }
        println!(
            "| RaBitQ, eps {eps} | {p50:.0} | {p99:.0} | {:.3} | {:.0} (Deckel bei {cut} von {}) |",
            hit as f64 / (queries.len() * K) as f64,
            refined as f64 / queries.len() as f64,
            queries.len()
        );
    }
    drop(s);
    // Voller int8-Scan: Index weg, dieselbe Suchfunktion.
    std::fs::remove_file(t.path().join("vectors.rbq")).unwrap();
    let s = Store::open(t.path(), Options::new(dim as u32)).unwrap();
    let (mut sc, mut out) = (RabitqScratch::default(), TopK::new(K));
    let p = RabitqParams::default();
    let (p50, p99) = timed(
        |i| {
            s.search_rabitq(&rq[i], Filter::Current, p, &mut sc, &mut out).unwrap();
        },
        60,
    );
    let r = recall(&|i| {
        let (mut sc, mut out) = (RabitqScratch::default(), TopK::new(K));
        s.search_rabitq(&rq[i], Filter::Current, p, &mut sc, &mut out).unwrap();
        ids(&out)
    });
    println!("| int8 über alle Zeilen | {p50:.0} | {p99:.0} | {r:.3} | {n} |");
    let (p50, _) = timed(|i| drop(s.rabitq_query(&queries[i]).unwrap()), 200);
    println!("Anfrage vorbereiten: {p50:.1} µs");
}

#[test]
#[ignore = "Messlauf"]
fn throughput_100k() {
    for dim in [384usize, 768, 1024] {
        let base = latent(100_000, dim, false);
        let queries = perturbed(&base, 0.5);
        throughput("latent", &base, &queries);
    }
}

#[test]
#[ignore = "Messlauf"]
fn throughput_real_and_clusters() {
    for d in datasets(100_000).into_iter().skip(2) {
        throughput(d.name, &d.base, &d.queries);
    }
}

#[test]
#[ignore = "Messlauf"]
fn seventy_thousand_resting_brains() {
    let t = TempDir::new("brains-70k");
    let (mut table, _) = BrainTable::open(t.path()).unwrap();
    let mut s = Store::open_tenant(t.path(), "vorlage", Options::new(384)).unwrap();
    let mut b = WriteBatch::new();
    b.put("k", b"x", &vector_for(1, 384), 0, 0);
    s.apply(&b).unwrap();
    let mut d = table.rest(s, 1).unwrap();
    let t0 = Instant::now();
    for i in 1..70_000 {
        d.tenant = format!("inst-{:032x}", i * 0x9E37_79B9_7F4Au64);
        table.put(&d).unwrap();
    }
    let put = t0.elapsed();
    table.sync().unwrap();
    println!(
        "\n70 000 Deskriptoren: {:.2} MB Slots, Datei {:.2} MB, Heap {:.2} MB, Schreiben {:.0} ns je Stück",
        table.len() as f64 * 512.0 / 1e6,
        table.mapped_bytes() as f64 / 1e6,
        table.heap_bytes() as f64 / 1e6,
        put.as_nanos() as f64 / 70_000.0
    );
    assert_eq!(table.len(), 70_000);
    drop(table);
    let t0 = Instant::now();
    let (table, r) = BrainTable::open(t.path()).unwrap();
    println!(
        "Öffnen mit Prüfung aller Slots: {:.1} ms, verworfen {}",
        t0.elapsed().as_secs_f64() * 1e3,
        r.bad_slots
    );
    let (p50, p99) = timed(|_| assert!(table.get(&d.tenant).unwrap().is_some()), 10_000);
    println!("Nachschlagen: p50 {p50:.2} µs, p99 {p99:.2} µs");
    println!("cgroup: {:?}", CgroupMemory::read());

    // Was dieselben Brains offen kosten: 200 echte Mandanten, Anstieg von VmRSS + geöffnete Dateien.
    let root = TempDir::new("brains-open");
    let open: Vec<Store> = {
        for i in 0..200 {
            let mut s = Store::open_tenant(root.path(), &format!("b{i}"), Options::new(384)).unwrap();
            s.apply(&b).unwrap();
            s.close().unwrap();
        }
        let before = rss_anon();
        let v: Vec<Store> = (0..200)
            .map(|i| Store::open_tenant(root.path(), &format!("b{i}"), Options::new(384)).unwrap())
            .collect();
        println!(
            "200 offene Mandanten: {:.0} KB anonymer Speicher je Mandant, 2 Dateihandles je Mandant",
            (rss_anon() - before) / 200.0
        );
        v
    };
    drop(open);
}

/// Anonymer Speicher des Prozesses in KB.
fn rss_anon() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("RssAnon:"))
                .and_then(|l| l.trim().trim_end_matches(" kB").parse().ok())
        })
        .unwrap_or(0.0)
}
