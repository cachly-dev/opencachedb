//! Auswertung auf echten Daten. Erst `pruefe/export.py <ordner>`, dann
//!
//! ```bash
//! cargo run --release -p cortex-ben --example realdata -- <ordner>
//! ```
//!
//! HotpotQA (distractor): je Frage 10 Absätze, 2 davon Belege. PAWS: Satzpaare mit fast gleichen
//! Wörtern, viele mit vertauschten Rollen. Gewichte und Schwellen kommen nur aus dem Einstellteil.

use std::collections::BTreeMap;
use std::path::Path;

use cortex_ben::bradley_terry::{Calibrator, Comparisons, Options};
use cortex_ben::cone::ConeBank;
use cortex_ben::levy::Similarity;
use cortex_ben::path::{Edge, Interval, TypedGraph};
use cortex_ben::pursuit::Evidence;
use cortex_ben::wasserstein::{Scratch, Slices};
use cortex_ben::{dot, normalize, Rng};

type Prior<'a> = (&'a str, &'a dyn Fn(usize, usize) -> f64);
type Res<T> = Result<T, Box<dyn std::error::Error>>;

struct Text {
    cls: Vec<f32>,
    ctx: Vec<f32>,
    words: Vec<f32>,
    idf: Vec<f32>,
}

struct Cand {
    text: Text,
    gold: bool,
    ce_small: f32,
    ce_large: f32,
    maxsim_full: f32,
}

struct Group {
    query: Text,
    cands: Vec<Cand>,
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn u32(&mut self) -> Res<u32> {
        let (a, b) = self.0.split_first_chunk::<4>().ok_or("Datei zu kurz")?;
        self.0 = b;
        Ok(u32::from_le_bytes(*a))
    }
    fn f32(&mut self) -> Res<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn vec(&mut self, n: usize) -> Res<Vec<f32>> {
        (0..n).map(|_| self.f32()).collect()
    }
    fn text(&mut self, dc: usize, d: usize) -> Res<Text> {
        let n = self.u32()? as usize;
        Ok(Text {
            cls: self.vec(dc)?,
            ctx: self.vec(n * d)?,
            words: self.vec(n * d)?,
            idf: self.vec(n)?,
        })
    }
}

fn load(path: &Path) -> Res<(usize, Vec<Group>)> {
    let raw = std::fs::read(path)?;
    // Kennung aus der Zeit, als das Crate cortex-jev2 hiess: vorhandene Exporte bleiben lesbar.
    let mut r = Reader(raw.strip_prefix(b"JEV2").ok_or("kein JEV2-Export")?);
    let (dc, d, n) = (r.u32()? as usize, r.u32()? as usize, r.u32()?);
    let mut out = Vec::new();
    for _ in 0..n {
        let query = r.text(dc, d)?;
        let k = r.u32()?;
        let mut cands = Vec::new();
        for _ in 0..k {
            let (gold, ce_small, ce_large, maxsim_full) = (r.u32()? == 1, r.f32()?, r.f32()?, r.f32()?);
            cands.push(Cand {
                text: r.text(dc, d)?,
                gold,
                ce_small,
                ce_large,
                maxsim_full,
            });
        }
        out.push(Group { query, cands });
    }
    Ok((d, out))
}

/// Mittlere Tokenrichtung und ihre Länge (nahe 1: ein Thema, klein: viele).
fn centroid(t: &Text, d: usize) -> (Vec<f32>, f32) {
    let n = (t.ctx.len() / d) as f32;
    let mut v: Vec<f32> = (0..d)
        .map(|k| t.ctx.iter().skip(k).step_by(d).sum::<f32>() / n)
        .collect();
    let len = dot(&v, &v).sqrt();
    normalize(&mut v);
    (v, len)
}

const NAMES: [&str; 8] = [
    "Kosinus (CLS)",
    "MaxSim Kontext",
    "MaxSim Woerter x IDF",
    "Wasserstein lokal",
    "Kegel",
    "Lévy Kontext",
    "Lévy Woerter",
    "Pfad (Titelverweise)",
];
const F: usize = NAMES.len();

struct Scorer {
    d: usize,
    slices: Slices,
    scratch: Scratch,
    sim: Similarity,
}

impl Scorer {
    fn new(d: usize) -> Res<Self> {
        Ok(Self {
            d,
            slices: Slices::new(d, 32, 7)?,
            scratch: Scratch::default(),
            sim: Similarity::default(),
        })
    }

    /// Alle Merkmale außer dem Pfad (Spalte 7 bleibt 0).
    fn features(&mut self, q: &Text, t: &Text, floors: [f32; 2]) -> Res<[f32; F]> {
        let mut f = [0f32; F];
        f[0] = dot(&q.cls, &t.cls);
        self.sim.fill(&q.ctx, &t.ctx, self.d)?;
        let m: Vec<f32> = self.sim.row_max().collect();
        f[1] = m.iter().sum::<f32>() / m.len() as f32;
        let hit = self.slices.local(
            &self.slices.query(&q.ctx)?,
            &self.slices.document(&t.ctx)?,
            2,
            &mut self.scratch,
        );
        f[3] = -hit.distance;
        self.sim.sharpen(floors[0]);
        f[5] = self.sim.order(hit.start, hit.start + hit.len).ratio();
        self.sim.fill(&q.words, &t.words, self.d)?;
        let idf: f32 = q.idf.iter().sum();
        f[2] = self.sim.row_max().zip(&q.idf).map(|(s, w)| s * w).sum::<f32>() / idf.max(1e-6);
        self.sim.sharpen(floors[1]);
        f[6] = self.sim.order(0, usize::MAX).ratio();
        // Ohne trainierte Radien bleibt nur ein Ersatz: Buendelung der Token als "Spezialitaet".
        let ((qv, ql), (dv, dl)) = (centroid(q, self.d), centroid(t, self.d));
        let mut bank = ConeBank::new(self.d, 0.1)?;
        bank.push(&dv, 0.5 + 3.0 * dl)?;
        let mut out = Vec::new();
        bank.score(&qv, 0.5 + 3.0 * ql, &mut out)?;
        f[4] = out[0].cos_theta;
        Ok(f)
    }
}

/// Belegkette "guter Text → nennt Titel → Kandidat", in beide Richtungen.
fn path_feature(base: &[f32], links: &[u32]) -> Res<Vec<f32>> {
    let top = base.iter().copied().fold(f32::MIN, f32::max);
    let n = base.len();
    let mut edges = Vec::new();
    for (i, mask) in links.iter().enumerate() {
        for j in (0..n).filter(|j| mask >> j & 1 == 1) {
            for (from, to) in [(i, j), (j, i)] {
                edges.push(Edge {
                    from: from as u32,
                    to: to as u32,
                    rel: 0,
                    weight: 0.0,
                    valid: Interval::ALWAYS,
                });
            }
        }
    }
    let starts: Vec<(u32, f32)> = base.iter().enumerate().map(|(i, b)| (i as u32, b - top)).collect();
    let floor = base.iter().copied().fold(f32::MAX, f32::min) - top;
    let mut out = vec![floor; n];
    for h in TypedGraph::new(n, edges)?
        .search(&starts, &[1], Interval::ALWAYS, 4)?
        .hits
    {
        out[h.node as usize] = h.score;
    }
    Ok(out)
}

fn ranked(s: &[f64]) -> Vec<usize> {
    let mut ix: Vec<usize> = (0..s.len()).collect();
    ix.sort_by(|a, b| s[*b].total_cmp(&s[*a]).then(a.cmp(b)));
    ix
}

/// (Anteil der Belege in den Top 2, beide Belege in den Top 2, Kehrwert des ersten Belegrangs)
fn judge(order: &[usize], g: &Group) -> [f64; 3] {
    let gold = g.cands.iter().filter(|c| c.gold).count().max(1);
    let hits = order[..2].iter().filter(|i| g.cands[**i].gold).count();
    let first = order
        .iter()
        .position(|i| g.cands[*i].gold)
        .map_or(0.0, |p| 1.0 / (p + 1) as f64);
    [hits as f64 / gold as f64, f64::from(u8::from(hits == 2)), first]
}

fn avg(v: &[[f64; 3]], k: usize) -> f64 {
    v.iter().map(|x| x[k]).sum::<f64>() / v.len() as f64
}

/// 95-%-Intervall der gepaarten Differenz (Bootstrap, fester Keim), in Prozentpunkten.
fn interval(a: &[f64], b: &[f64]) -> (f64, f64, f64) {
    let diff: Vec<f64> = a.iter().zip(b).map(|(x, y)| 100.0 * (x - y)).collect();
    let mut r = Rng(42);
    let mean = |v: f64| v / diff.len() as f64;
    let mut m: Vec<f64> = (0..5000)
        .map(|_| mean((0..diff.len()).map(|_| diff[r.below(diff.len())]).sum()))
        .collect();
    m.sort_unstable_by(f64::total_cmp);
    (mean(diff.iter().sum()), m[125], m[4874])
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Set,
    /// Gleiche Belege, aber addiert: ohne Wechselwirkung zwischen den Texten.
    Sum,
    /// Facetten der falschen Frage: Der Gewinn muss verschwinden.
    Foreign,
}

/// Belegauswahl mit den Fragetoken als Facetten, gewichtet nach Seltenheit.
fn cover(q: &Text, g: &Group, score: &[f64], d: usize, floor: f32, lambda: f32, mode: Mode) -> Res<Vec<usize>> {
    let low = score.iter().copied().fold(f64::MAX, f64::min);
    let prior: Vec<f32> = score.iter().map(|x| (x - low) as f32).collect();
    let (mut sim, mut support) = (Similarity::default(), Vec::new());
    for c in &g.cands {
        sim.fill(&q.words, &c.text.words, d)?;
        support.extend(sim.row_max().map(|x| ((x - floor) / (1.0 - floor)).clamp(0.0, 1.0)));
    }
    let total: f32 = q.idf.iter().sum();
    let weights: Vec<f32> = q.idf.iter().map(|w| lambda * w / total).collect();
    if mode == Mode::Sum {
        let sums = support.chunks(weights.len()).zip(&prior);
        return Ok(ranked(
            &sums.map(|(p, a)| f64::from(a + dot(p, &weights))).collect::<Vec<_>>(),
        ));
    }
    let origins: Vec<u32> = (0..g.cands.len() as u32).collect();
    let e = Evidence {
        support: &support,
        weights: &weights,
        origins: &origins,
        prior: &prior,
    };
    Ok(e.select(g.cands.len())?.picks)
}

/// Mittel und Streuung je Merkmal aus dem Einstellteil: macht `l2` für alle Merkmale gleich streng.
struct Scale([(f32, f32); F]);

impl Scale {
    fn new<'a>(rows: impl Iterator<Item = &'a [f32; F]> + Clone) -> Self {
        let n = rows.clone().count() as f32;
        Self(std::array::from_fn(|k| {
            let m = rows.clone().map(|f| f[k]).sum::<f32>() / n;
            let v = rows.clone().map(|f| (f[k] - m).powi(2)).sum::<f32>() / n;
            (m, v.sqrt().max(1e-6))
        }))
    }
    fn on(&self, f: &[f32; F], use_: &[usize]) -> Vec<f32> {
        use_.iter().map(|&k| (f[k] - self.0[k].0) / self.0[k].1).collect()
    }
}

fn fit(groups: &[Group], feats: &[Vec<[f32; F]>], scale: &Scale, use_: &[usize]) -> Res<Calibrator> {
    let mut c = Comparisons::new(use_.len());
    for (g, f) in groups.iter().zip(feats) {
        for i in (0..f.len()).filter(|i| g.cands[*i].gold) {
            for j in (0..f.len()).filter(|j| !g.cands[*j].gold) {
                c.beats(&scale.on(&f[i], use_), &scale.on(&f[j], use_))?;
            }
        }
    }
    let cal = c.fit(Options::default())?;
    assert!(cal.converged, "Kalibrator nicht konvergiert");
    Ok(cal)
}

/// Fragen `dev..SEEN` lagen beim Entwickeln offen und zählen deshalb nicht mehr als Prüfteil.
const SEEN: usize = 700;

fn hotpot(dir: &Path, dev: usize) -> Res<()> {
    let (d, mut groups) = load(&dir.join("hotpot.bin"))?;
    groups.drain(dev..SEEN);
    let raw = std::fs::read(dir.join("links.bin"))?;
    let mut links: Vec<u32> = {
        let mut r = Reader(&raw);
        (0..raw.len() / 4).map(|_| r.u32()).collect::<Res<_>>()?
    };
    links.drain(dev * 10..SEEN * 10);
    let mut s = Scorer::new(d)?;
    let mut feats: Vec<Vec<[f32; F]>> = Vec::new();
    for (gi, g) in groups.iter().enumerate() {
        let mut f = g
            .cands
            .iter()
            .map(|c| s.features(&g.query, &c.text, [0.5, 0.5]))
            .collect::<Res<Vec<_>>>()?;
        let base: Vec<f32> = f.iter().map(|x| x[1]).collect();
        let p = path_feature(&base, &links[gi * 10..gi * 10 + 10])?;
        f.iter_mut().zip(p).for_each(|(f, p)| f[7] = p);
        feats.push(f);
    }
    let (test, tf) = (&groups[dev..], &feats[dev..]);
    let scale = Scale::new(feats[..dev].iter().flatten());
    println!(
        "\n## HotpotQA: {dev} Fragen zum Einstellen, {} zum Pruefen\n",
        test.len()
    );
    println!("| Verfahren | Belege in Top 2 | beide in Top 2 | MRR |\n|---|---:|---:|---:|");
    let mut all: BTreeMap<String, Vec<[f64; 3]>> = BTreeMap::new();
    let mut show = |name: &str, order: &dyn Fn(usize) -> Vec<usize>| {
        let v: Vec<[f64; 3]> = test.iter().enumerate().map(|(i, g)| judge(&order(i), g)).collect();
        println!(
            "| {name} | {:.1} % | {:.1} % | {:.3} |",
            100.0 * avg(&v, 0),
            100.0 * avg(&v, 1),
            avg(&v, 2)
        );
        all.insert(name.to_string(), v);
    };
    let by = |f: &dyn Fn(usize, usize) -> f64, i: usize| ranked(&(0..10).map(|j| f(i, j)).collect::<Vec<_>>());
    show("Kontrolle: Zufall", &|i| {
        let mut r = Rng(i as u64);
        by(&|_, _| 0.0, i)
            .into_iter()
            .map(|j| (r.next_u64(), j))
            .collect::<BTreeMap<_, _>>()
            .into_values()
            .collect()
    });
    for (k, name) in NAMES.iter().enumerate() {
        show(&format!("nur {name}"), &|i| by(&|i, j| f64::from(tf[i][j][k]), i));
    }
    show("MaxSim Kontext, volle 384 Dim.", &|i| {
        by(&|i, j| f64::from(test[i].cands[j].maxsim_full), i)
    });
    let every: Vec<usize> = (0..F).collect();
    let mut arms = vec![
        ("Mischung alle", every.clone()),
        ("Mischung nur Standard (Kosinus + MaxSim)", vec![0, 1, 2]),
        ("Mischung alle ohne Pfad", (0..7).collect()),
    ];
    for (name, k) in [("Wasserstein", vec![3]), ("Kegel", vec![4]), ("Lévy", vec![5, 6])] {
        arms.push((name, every.iter().copied().filter(|x| !k.contains(x)).collect()));
    }
    let mut full = None;
    for (i, (name, use_)) in arms.iter().enumerate() {
        let cal = fit(&groups[..dev], &feats[..dev], &scale, use_)?;
        let name = if i > 2 {
            format!("Mischung ohne {name}")
        } else {
            name.to_string()
        };
        show(&name, &|i| by(&|i, j| cal.score(&scale.on(&tf[i][j], use_)), i));
        if i == 0 {
            full = Some(cal);
        }
    }
    let full = full.ok_or("keine Mischung")?;
    // Belegauswahl auf verschiedenen Einzelpunktwerten. Jeder Arm stellt Schwelle und lambda selbst
    // auf dem Einstellteil ein, auch die Cross-Encoder und die Gegenproben.
    let mix = |i: usize, j: usize| full.score(&scale.on(&feats[i][j], &every));
    let priors: [Prior; 4] = [
        ("Mischung alle", &mix),
        ("Kosinus", &|i, j| f64::from(feats[i][j][0])),
        ("MiniLM-L6", &|i, j| f64::from(groups[i].cands[j].ce_small)),
        ("bge-reranker-v2-m3", &|i, j| f64::from(groups[i].cands[j].ce_large)),
    ];
    let mut arms: Vec<(String, usize, Mode)> = vec![
        (
            "Gegenprobe: Mischung + Deckung einer fremden Frage".into(),
            0,
            Mode::Foreign,
        ),
        (
            "Gegenprobe: Mischung + Deckung als Summe statt Menge".into(),
            0,
            Mode::Sum,
        ),
    ];
    arms.extend(
        priors
            .iter()
            .enumerate()
            .map(|(k, p)| (format!("{} + Belegauswahl", p.0), k, Mode::Set)),
    );
    let mut tuned = Vec::new();
    for (name, k, mode) in &arms {
        let prior = priors[*k].1;
        let all_scores: Vec<f64> = (0..dev).flat_map(|i| (0..10).map(move |j| prior(i, j))).collect();
        let m = all_scores.iter().sum::<f64>() / all_scores.len() as f64;
        let sd = (all_scores.iter().map(|x| (x - m).powi(2)).sum::<f64>() / all_scores.len() as f64).sqrt();
        let select = |i: usize, floor: f32, lambda: f32| -> Vec<usize> {
            let p: Vec<f64> = (0..10).map(|j| prior(i, j) / sd).collect();
            let q = if *mode == Mode::Foreign {
                (i + 1) % groups.len()
            } else {
                i
            };
            cover(&groups[q].query, &groups[i], &p, d, floor, lambda, *mode).expect("gueltige Eingabe")
        };
        let mut best = (f64::MIN, 0.0, 0.0);
        for floor in [0.1, 0.3, 0.6, 0.9] {
            for lambda in [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0] {
                let v: Vec<[f64; 3]> = (0..dev).map(|i| judge(&select(i, floor, lambda), &groups[i])).collect();
                if avg(&v, 0) > best.0 {
                    best = (avg(&v, 0), floor, lambda);
                }
            }
        }
        show(name, &|i| select(dev + i, best.1, best.2));
        tuned.push(format!("- {name}: Schwelle {}, lambda {}", best.1, best.2));
    }
    show("Kontrolle: Reihenfolge der Eingabe", &|_| (0..10).collect());
    show("Cross-Encoder MiniLM-L6 (22M, int8)", &|i| {
        by(&|i, j| f64::from(test[i].cands[j].ce_small), i)
    });
    show("Cross-Encoder bge-reranker-v2-m3 (568M, int8)", &|i| {
        by(&|i, j| f64::from(test[i].cands[j].ce_large), i)
    });
    println!("\nEingestellt auf:\n{}", tuned.join("\n"));
    println!("\nGewichte der Mischung (standardisierte Merkmale):");
    NAMES
        .iter()
        .zip(full.weights())
        .for_each(|(n, w)| println!("- {n}: {w:.3}"));
    println!("\nGepaarte Differenzen, Belege in Top 2, Punkte [95 %]:");
    const MIX: &str = "Mischung alle";
    const BEST: &str = "Mischung alle + Belegauswahl";
    const LARGE: &str = "Cross-Encoder bge-reranker-v2-m3 (568M, int8)";
    for (one, two) in [
        (MIX, "Mischung nur Standard (Kosinus + MaxSim)"),
        (MIX, "Mischung alle ohne Pfad"),
        (MIX, "Mischung ohne Wasserstein"),
        (MIX, "Mischung ohne Kegel"),
        (MIX, "Mischung ohne Lévy"),
        (BEST, MIX),
        (BEST, "Gegenprobe: Mischung + Deckung einer fremden Frage"),
        (BEST, "Gegenprobe: Mischung + Deckung als Summe statt Menge"),
        (BEST, "Cross-Encoder MiniLM-L6 (22M, int8)"),
        (BEST, LARGE),
        (BEST, "bge-reranker-v2-m3 + Belegauswahl"),
        ("bge-reranker-v2-m3 + Belegauswahl", LARGE),
    ] {
        let col = |n: &str| all[n].iter().map(|x| x[0]).collect::<Vec<f64>>();
        let (m, lo, hi) = interval(&col(one), &col(two));
        println!("- {one} − {two}: {m:+.1} [{lo:+.1}, {hi:+.1}]");
    }
    Ok(())
}

/// Fläche unter der ROC-Kurve, Gleichstände zählen halb.
fn auc(scores: &[f64], gold: &[bool]) -> f64 {
    let mut ix: Vec<usize> = (0..scores.len()).collect();
    ix.sort_by(|a, b| scores[*a].total_cmp(&scores[*b]));
    let (mut rank_sum, mut i) = (0f64, 0);
    while i < ix.len() {
        let mut j = i;
        while j < ix.len() && scores[ix[j]] == scores[ix[i]] {
            j += 1;
        }
        let rank = (i + j + 1) as f64 / 2.0;
        rank_sum += rank * ix[i..j].iter().filter(|k| gold[**k]).count() as f64;
        i = j;
    }
    let pos = gold.iter().filter(|g| **g).count() as f64;
    (rank_sum - pos * (pos + 1.0) / 2.0) / (pos * (gold.len() as f64 - pos))
}

fn paws(dir: &Path, dev: usize) -> Res<()> {
    let (d, groups) = load(&dir.join("paws.bin"))?;
    let gold: Vec<bool> = groups.iter().map(|g| g.cands[0].gold).collect();
    let mut s = Scorer::new(d)?;
    let mut rows = |range: std::ops::Range<usize>, floors| -> Res<Vec<[f32; F]>> {
        groups[range]
            .iter()
            .map(|g| s.features(&g.query, &g.cands[0].text, floors))
            .collect()
    };
    let col = |v: &[[f32; F]], k: usize| v.iter().map(|f| f64::from(f[k])).collect::<Vec<_>>();
    let mut best = [(0.0, 0.5f32); 2];
    for floor in [0.0, 0.3, 0.5, 0.7, 0.9] {
        let v = rows(0..dev, [floor; 2])?;
        for (b, k) in best.iter_mut().zip([5, 6]) {
            let a = auc(&col(&v, k), &gold[..dev]);
            if a > b.0 {
                *b = (a, floor);
            }
        }
    }
    let feats = rows(0..groups.len(), [best[0].1, best[1].1])?;
    let test = &gold[dev..];
    println!(
        "\n## PAWS: {dev} Paare zum Einstellen, {} zum Pruefen ({:.0} % gleichbedeutend)\n",
        test.len(),
        100.0 * test.iter().filter(|g| **g).count() as f64 / test.len() as f64
    );
    println!("| Verfahren | AUC |\n|---|---:|");
    for (k, name) in NAMES.iter().enumerate().take(F - 1) {
        println!("| nur {name} | {:.3} |", auc(&col(&feats[dev..], k), test));
    }
    let scale = Scale::new(feats[..dev].iter());
    let mut mixes = Vec::new();
    for (name, use_) in [
        ("Mischung alle", vec![0, 1, 2, 3, 4, 5, 6]),
        ("Mischung ohne Lévy", vec![0, 1, 2, 3, 4]),
    ] {
        let mut c = Comparisons::new(use_.len());
        for (f, g) in feats[..dev].iter().zip(&gold) {
            c.anchor(&scale.on(f, &use_), *g)?;
        }
        let cal = c.fit(Options::default())?;
        let v: Vec<f64> = feats[dev..].iter().map(|f| cal.score(&scale.on(f, &use_))).collect();
        println!("| {name} | {:.3} |", auc(&v, test));
        mixes.push(v);
    }
    let ce = |f: fn(&Cand) -> f32| {
        groups[dev..]
            .iter()
            .map(|g| f64::from(f(&g.cands[0])))
            .collect::<Vec<_>>()
    };
    println!(
        "| Cross-Encoder MiniLM-L6 (nicht dafuer trainiert) | {:.3} |",
        auc(&ce(|c| c.ce_small), test)
    );
    println!(
        "| Cross-Encoder bge-reranker-v2-m3 (nicht dafuer trainiert) | {:.3} |",
        auc(&ce(|c| c.ce_large), test)
    );
    let mut r = Rng(42);
    let mut diff: Vec<f64> = (0..1000)
        .map(|_| {
            let ix: Vec<usize> = (0..test.len()).map(|_| r.below(test.len())).collect();
            let g: Vec<bool> = ix.iter().map(|i| test[*i]).collect();
            let a = |k: usize| auc(&ix.iter().map(|i| mixes[k][*i]).collect::<Vec<f64>>(), &g);
            a(0) - a(1)
        })
        .collect();
    diff.sort_unstable_by(f64::total_cmp);
    println!("\nAUC-Gewinn durch Lévy, 95 %: [{:+.3}, {:+.3}]", diff[25], diff[974]);
    println!("\nSchwellen: Kontext {}, Woerter {}", best[0].1, best[1].1);
    Ok(())
}

fn main() -> Res<()> {
    let dir = std::env::args()
        .nth(1)
        .ok_or("Ordner mit hotpot.bin, links.bin und paws.bin angeben")?;
    let dir = Path::new(&dir);
    hotpot(dir, 300)?;
    if dir.join("paws.bin").exists() {
        paws(dir, 1000)?;
    }
    Ok(())
}
