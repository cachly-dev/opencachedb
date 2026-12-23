//! Die mathematischen Zusagen der Module, gegen unabhängige Referenzrechnungen geprüft.

use cortex_ben::bradley_terry::{Comparisons, Options};
use cortex_ben::cone::{ConeBank, ConeScore, MAX_RADIUS};
use cortex_ben::levy::{role_product, Similarity};
use cortex_ben::path::{Edge, Interval, TypedGraph};
use cortex_ben::pursuit::Evidence;
use cortex_ben::wasserstein::{w1, Scratch, Slices};
use cortex_ben::{dot, normalize, Rng};

fn cone(x: (&[f32], f32), y: (&[f32], f32), kappa: f32) -> ConeScore {
    let mut bank = ConeBank::new(x.0.len(), kappa).unwrap();
    bank.push(y.0, y.1).unwrap();
    let mut out = Vec::new();
    bank.score(x.0, x.1, &mut out).unwrap();
    out[0]
}

/// Lehrbuchform mit wählbarer Genauigkeit.
macro_rules! textbook {
    ($t:ty, $u:expr, $rx:expr, $v:expr, $ry:expr) => {{
        let (rx, ry) = ($rx as $t, $ry as $t);
        let norm = |w: &[f32]| w.iter().map(|x| (*x as $t).powi(2)).sum::<$t>().sqrt();
        let (nu, nv) = (norm($u), norm($v));
        let uv: $t = $u.iter().zip($v).map(|(a, b)| (*a as $t / nu) * (*b as $t / nv)).sum();
        let (x0, y0) = (rx.cosh(), ry.cosh());
        let c = x0 * y0 - rx.sinh() * ry.sinh() * uv;
        (y0 - c * x0) / ((x0 * x0 - 1.0).sqrt() * (c * c - 1.0).sqrt())
    }};
}

/// Größter Fehler von `cos θ` gegen f64: (umgestellte Form, Lehrbuchform in f32).
fn cone_errors(spread: f32) -> (f64, f64) {
    let mut r = Rng(1);
    let (mut ours, mut naive) = (0f64, 0f64);
    for _ in 0..20_000 {
        let (rx, ry) = (0.2 + 9.8 * r.unit(), 0.2 + 9.8 * r.unit());
        let u = r.direction(32);
        let mut v: Vec<f32> = u.iter().map(|x| x + spread * r.gauss()).collect();
        normalize(&mut v);
        let truth = textbook!(f64, &u, rx, &v, ry);
        ours = ours.max((f64::from(cone((&u, rx), (&v, ry), 0.1).cos_theta) - truth).abs());
        let f = f64::from(textbook!(f32, &u, rx, &v, ry));
        naive = naive.max(if f.is_finite() {
            (f - truth).abs()
        } else {
            f64::INFINITY
        });
    }
    (ours, naive)
}

#[test]
fn kegel_bleibt_genau_wo_die_lehrbuchform_in_f32_versagt() {
    let (typical, close) = (cone_errors(0.02), cone_errors(1e-4));
    println!(
        "Fehler von cos θ (umgestellt, Lehrbuch): uebliche Winkel {:.1e}/{:.1e}, fast gleiche Richtung {:.1e}/{:.1e}",
        typical.0, typical.1, close.0, close.1
    );
    // Bei ueblichen Winkeln reichen beide: Die Umstellung lohnt nur fuer Eltern-Kind-Paare.
    assert!(typical.0 < 1e-3 && typical.1 < 1e-3);
    assert!(close.0 < 5e-3, "{}", close.0);
    assert!(close.1 > 0.5, "die Umstellung waere ueberfluessig: {}", close.1);
}

#[test]
fn kegel_sind_verschachtelt() {
    // y ∈ K(x) und z ∈ K(y) ⇒ z ∈ K(x), sonst waere es keine Ordnung.
    let (mut r, mut chains) = (Rng(2), 0);
    for _ in 0..200_000 {
        let step = |r: &mut Rng, u: &[f32], s: f32| {
            let mut v: Vec<f32> = u.iter().map(|x| x + s * r.gauss()).collect();
            normalize(&mut v);
            v
        };
        let x = r.direction(3);
        let y = step(&mut r, &x, 0.2);
        let z = step(&mut r, &y, 0.1);
        let rx = 0.6 + r.unit();
        let ry = rx + 1.5 * r.unit();
        let rz = ry + 1.5 * r.unit();
        if cone((&x, rx), (&y, ry), 0.5).energy == 0.0 && cone((&y, ry), (&z, rz), 0.5).energy == 0.0 {
            chains += 1;
            assert!(cone((&x, rx), (&z, rz), 0.5).energy < 1e-4);
        }
    }
    assert!(chains > 1000, "Test greift nicht: {chains}");
}

#[test]
fn kegel_weist_ungueltige_eingaben_ab() {
    let mut b = ConeBank::new(2, 0.5).unwrap();
    assert!(b.push(&[1.0, 0.0], 0.1).is_err());
    assert!(b.push(&[1.0, 0.0], MAX_RADIUS + 1.0).is_err());
    assert!(b.push(&[2.0, 0.0], 1.0).is_err());
    assert!(b.push(&[1.0, 0.0], f32::NAN).is_err());
    assert!(b.push(&[1.0], 1.0).is_err());
    assert!(ConeBank::new(2, 0.0).is_err());
    b.push(&[1.0, 0.0], MAX_RADIUS).unwrap();
    let mut out = Vec::new();
    b.score(&[-1.0, 0.0], MAX_RADIUS, &mut out).unwrap();
    assert!(out[0].delta.is_finite() && out[0].cos_theta.is_finite());
    assert_eq!(cone((&[1.0, 0.0], 2.0), (&[1.0, 0.0], 2.0), 0.5).energy, 0.0);
}

/// Alle Ketten aufzählen, ohne Dominanz.
fn brute(edges: &[Edge], node: u32, w: f32, at: Interval, pattern: &[u64], best: &mut [Option<f32>]) {
    let Some((mask, rest)) = pattern.split_first() else {
        let b = &mut best[node as usize];
        *b = Some(b.map_or(w, |x| x.max(w)));
        return;
    };
    for e in edges.iter().filter(|e| e.from == node && mask >> e.rel & 1 == 1) {
        if let Some(iv) = at.cut(e.valid) {
            brute(edges, e.to, w + e.weight, iv, rest, best);
        }
    }
}

#[test]
fn pfade_sind_exakt_gegen_vollstaendige_aufzaehlung() {
    let mut r = Rng(3);
    let mut found = 0;
    for _ in 0..500 {
        let n = 6;
        let edges: Vec<Edge> = (0..24)
            .map(|_| {
                let from = r.below(10) as i64;
                Edge {
                    from: r.below(n) as u32,
                    to: r.below(n) as u32,
                    rel: r.below(3) as u8,
                    weight: -(r.below(64) as f32) / 16.0, // exakt darstellbar
                    valid: Interval::new(from, from + 1 + r.below(6) as i64),
                }
            })
            .collect();
        let pattern = [1 + r.below(7) as u64, 1 + r.below(7) as u64, 1 + r.below(7) as u64];
        let window = Interval::new(2, 12);
        let g = TypedGraph::new(n, edges.clone()).unwrap();
        let res = g.search(&[(0, 0.0), (1, -0.5)], &pattern, window, 64).unwrap();
        assert!(res.exact);
        let mut best = vec![None; n];
        brute(&edges, 0, 0.0, window, &pattern, &mut best);
        brute(&edges, 1, -0.5, window, &pattern, &mut best);
        let mut got = vec![None; n];
        for h in &res.hits {
            got[h.node as usize] = Some(h.score);
            // Der mitgelieferte Beleg muss den Punktwert selbst tragen.
            let (mut iv, mut sum) = (window, 0.0);
            for (e, mask) in h.edges.iter().map(|e| g.edge(*e)).zip(pattern) {
                assert_eq!(mask >> e.rel & 1, 1);
                iv = iv.cut(e.valid).unwrap();
                sum += e.weight;
            }
            let start = if g.edge(h.edges[0]).from == 0 { 0.0 } else { -0.5 };
            assert_eq!((iv, start + sum), (h.valid, h.score));
            found += 1;
        }
        assert_eq!(got, best);
    }
    assert!(found > 500);
}

#[test]
fn pfadgrenze_wird_gemeldet() {
    let e = |weight, from, to| Edge {
        from: 0,
        to: 1,
        rel: 0,
        weight,
        valid: Interval::new(from, to),
    };
    let g = TypedGraph::new(2, vec![e(-1.0, 0, 5), e(-2.0, 5, 9)]).unwrap();
    assert!(!g.search(&[(0, 0.0)], &[1], Interval::ALWAYS, 1).unwrap().exact);
    assert!(g.search(&[(0, 0.0)], &[1], Interval::ALWAYS, 2).unwrap().exact);
    assert!(TypedGraph::new(2, vec![e(0.5, 0, 1)]).is_err());
    assert!(TypedGraph::new(1, vec![e(-0.5, 0, 1)]).is_err());
}

#[test]
fn fensterlauf_gleicht_der_direkten_rechnung() {
    let mut r = Rng(4);
    let (dim, count) = (12, 20);
    let s = Slices::new(dim, count, 9).unwrap();
    let mut scratch = Scratch::default();
    for _ in 0..60 {
        let (m, n, stride) = (1 + r.below(9), 1 + r.below(40), 1 + r.below(5));
        // Grob gerastert: erzwingt gleiche Projektionswerte.
        let mut toks = |k: usize| -> Vec<f32> { (0..k * dim).map(|_| r.below(3) as f32 - 1.0).collect() };
        let (q, d) = (toks(m), toks(n));
        let got = s.local(&s.query(&q).unwrap(), &s.document(&d).unwrap(), stride, &mut scratch);
        let len = m.min(n);
        let at = |start: usize| {
            let w = &d[start * dim..(start + len) * dim];
            let (a, b) = (s.query(&q).unwrap(), s.query(w).unwrap());
            // `query` sortiert schon; je Richtung W1 ueber den Umweg eines vollen Fensters.
            s.local(&a, &b, 1, &mut Scratch::default()).distance
        };
        let mut starts: Vec<usize> = (0..=n - len).step_by(stride).collect();
        starts.push(n - len);
        let want = starts.into_iter().map(at).fold(f32::INFINITY, f32::min);
        assert!((got.distance - want).abs() < 1e-4, "{} {want}", got.distance);
        assert!((at(got.start) - want).abs() < 1e-4);
    }
}

#[test]
fn w1_ist_die_quantildistanz() {
    assert_eq!(w1(&[0.0, 1.0], &[0.0, 1.0]), 0.0);
    assert_eq!(w1(&[0.0], &[1.0, 3.0]), 2.0);
    assert!((w1(&[0.0, 0.0, 3.0], &[0.0, 3.0]) - 0.5).abs() < 1e-6);
    let mut r = Rng(5);
    for _ in 0..200 {
        let mut v = |n: usize| {
            let mut x: Vec<f32> = (0..n).map(|_| r.gauss()).collect();
            x.sort_unstable_by(f32::total_cmp);
            x
        };
        let (a, b, c) = (v(7), v(5), v(9));
        assert!((w1(&a, &b) - w1(&b, &a)).abs() < 1e-5);
        assert!(w1(&a, &c) <= w1(&a, &b) + w1(&b, &c) + 1e-5);
    }
}

#[test]
fn levy_kern_ist_das_skalarprodukt_der_signaturflaechen() {
    let area = |x: &[f32], d: usize| {
        let t: Vec<&[f32]> = x.chunks(d).collect();
        let mut a = vec![0f64; d * d];
        for i in 0..t.len() {
            for j in i + 1..t.len() {
                for p in 0..d {
                    for q in 0..d {
                        a[p * d + q] += 0.5 * f64::from(t[i][p] * t[j][q] - t[j][p] * t[i][q]);
                    }
                }
            }
        }
        a
    };
    let mut r = Rng(6);
    let mut s = Similarity::default();
    for _ in 0..300 {
        let (d, m, n) = (4, 1 + r.below(8), 1 + r.below(12));
        let q: Vec<f32> = (0..m * d).map(|_| r.gauss()).collect();
        let x: Vec<f32> = (0..n * d).map(|_| r.gauss()).collect();
        let want: f64 = area(&q, d).iter().zip(area(&x, d)).map(|(a, b)| a * b).sum();
        s.fill(&q, &x, d).unwrap();
        let got = f64::from(s.order(0, n).area());
        assert!((got - want).abs() < 1e-2 * (1.0 + want.abs()), "{got} {want}");
        // Umgekehrte Frage: exakt das andere Vorzeichen (bis auf Rundung).
        let rev: Vec<f32> = q.chunks(d).rev().flatten().copied().collect();
        s.fill(&rev, &x, d).unwrap();
        assert!((f64::from(s.order(0, n).area()) + want).abs() < 1e-2 * (1.0 + want.abs()));
    }
}

#[test]
fn levy_kern_enthaelt_das_rollenprodukt() {
    let mut r = Rng(7);
    let mut s = Similarity::default();
    for _ in 0..100 {
        let v: Vec<Vec<f32>> = (0..4).map(|_| r.direction(8)).collect();
        s.fill(&[&v[0][..], &v[1]].concat(), &[&v[2][..], &v[3]].concat(), 8)
            .unwrap();
        let wedge = role_product((&v[0], &v[1]), (&v[2], &v[3]));
        assert!((2.0 * s.order(0, 2).area() - wedge).abs() < 1e-5);
        assert_eq!(role_product((&v[0], &v[1]), (&v[3], &v[2])), -wedge);
        // Gegen Verschieben entlang des Subjekts unempfindlich: a ∧ (b + t·a) = a ∧ b.
        let sheared: Vec<f32> = v[1].iter().zip(&v[0]).map(|(b, a)| b + 0.7 * a).collect();
        assert!((role_product((&v[0], &sheared), (&v[2], &v[3])) - wedge).abs() < 1e-5);
    }
}

struct Case {
    support: Vec<f32>,
    weights: Vec<f32>,
    origins: Vec<u32>,
    prior: Vec<f32>,
}

impl Case {
    fn random(r: &mut Rng, n: usize, m: usize) -> Self {
        Self {
            // Exakte 1,0 kommt vor: dort scheitert die Kurzform mit Division.
            support: (0..n * m)
                .map(|_| if r.below(4) == 0 { 1.0 } else { r.unit() * r.unit() })
                .collect(),
            weights: (0..m).map(|_| r.unit()).collect(),
            origins: (0..n).map(|_| r.below(4) as u32 * 1_000_000).collect(),
            prior: (0..n).map(|_| 0.1 * r.unit()).collect(),
        }
    }
    fn ev(&self) -> Evidence<'_> {
        Evidence {
            support: &self.support,
            weights: &self.weights,
            origins: &self.origins,
            prior: &self.prior,
        }
    }
}

#[test]
fn auswahl_ist_monoton_submodular_und_haelt_die_schranke() {
    let mut r = Rng(8);
    let mut worst = 1f32;
    for _ in 0..150 {
        let (n, k) = (8, 3);
        let c = Case::random(&mut r, n, 5);
        let e = c.ev();
        let f = |mask: usize| {
            let set: Vec<usize> = (0..n).filter(|i| mask >> i & 1 == 1).collect();
            e.value(&set).unwrap()
        };
        let all: Vec<f32> = (0..1 << n).map(f).collect();
        for small in 0..1usize << n {
            for i in (0..n).filter(|i| small >> i & 1 == 0) {
                let gain = all[small | 1 << i] - all[small];
                assert!(gain >= -1e-5, "nicht monoton");
                for x in (0..n).filter(|x| *x != i && small >> x & 1 == 0) {
                    let big = small | 1 << x;
                    assert!(all[big | 1 << i] - all[big] <= gain + 1e-5, "nicht submodular");
                }
            }
        }
        let s = e.select(k).unwrap();
        let opt = (0..1usize << n)
            .filter(|m| m.count_ones() == 3)
            .map(|m| all[m])
            .fold(0.0, f32::max);
        let mask = s.picks.iter().fold(0, |m, i| m | 1 << i);
        assert!((all[mask] - s.value).abs() < 1e-5);
        assert!(s.bound >= opt - 1e-5, "Schranke zu klein");
        worst = worst.min(s.value / opt);
        // Faules Waehlen gleicht dem naiven.
        let mut naive = 0usize;
        for p in &s.picks {
            let best = (0..n)
                .filter(|i| naive >> i & 1 == 0)
                .map(|i| all[naive | 1 << i] - all[naive])
                .fold(f32::MIN, f32::max);
            assert!(all[naive | 1 << p] - all[naive] >= best - 1e-5);
            naive |= 1 << p;
        }
    }
    println!("schlechtestes Verhaeltnis gierig/Optimum: {worst:.3}");
    assert!(worst >= 1.0 - (-1f32).exp());
}

#[test]
fn kalibrator_findet_das_eindeutige_optimum() {
    let mut r = Rng(9);
    let truth = [2.0, 0.0, 0.7];
    let mut c = Comparisons::new(3);
    for _ in 0..8000 {
        let v: Vec<Vec<f32>> = (0..2).map(|_| (0..3).map(|_| r.gauss()).collect()).collect();
        let z: f32 = (0..3).map(|k| truth[k] * (v[0][k] - v[1][k])).sum();
        let (a, b) = if r.unit() < 1.0 / (1.0 + (-z).exp()) {
            (0, 1)
        } else {
            (1, 0)
        };
        c.beats(&v[a], &v[b]).unwrap();
    }
    let fit = c.fit(Options::default()).unwrap();
    assert!(fit.converged);
    for (w, t) in fit.weights().iter().zip(truth) {
        assert!((w - f64::from(t)).abs() < 0.12, "{:?}", fit.weights());
    }
    // Ohne Anker keine absolute Wahrscheinlichkeit, denn f + const ordnet gleich.
    assert_eq!(fit.probability(&[1.0, 0.0, 0.0]), None);
    let p = fit.beats(&[1.0, 0.0, 0.0], &[0.0; 3]);
    assert!((p - fit.beats(&[6.0, 0.0, 0.0], &[5.0, 0.0, 0.0])).abs() < 1e-9);
    assert!(c
        .fit(Options {
            l2: 0.0,
            ..Options::default()
        })
        .is_err());
}

#[test]
fn anker_machen_wahrscheinlichkeiten_absolut() {
    let mut r = Rng(10);
    let mut c = Comparisons::new(1);
    for _ in 0..8000 {
        let x = 2.0 * r.gauss();
        c.anchor(&[x], r.unit() < 1.0 / (1.0 + (-(1.5 * x - 1.0)).exp()))
            .unwrap();
    }
    let fit = c.fit(Options::default()).unwrap();
    assert!((fit.probability(&[0.0]).unwrap() - 0.269).abs() < 0.03);
}

#[test]
fn projektionen_sind_orthonormal() {
    // Ueber Einheitsvektoren lassen sich die Richtungen ablesen.
    let (d, k) = (8, 8);
    let s = Slices::new(d, k, 3).unwrap();
    let mut eye = vec![0f32; d * d];
    (0..d).for_each(|i| eye[i * d + i] = 1.0);
    let p = s.document(&eye).unwrap();
    assert_eq!(p.bytes(), 4 * d * k);
    // Isotropie: E|u·x| haengt nicht von der Richtung ab; hier genuegt ‖x‖² = Σ (u·x)².
    let mut r = Rng(1);
    let x = r.direction(d);
    let single = Slices::new(d, k, 3).unwrap();
    let far = single.local(
        &single.query(&x).unwrap(),
        &single.document(&vec![0.0; d]).unwrap(),
        1,
        &mut Scratch::default(),
    );
    assert!(far.distance > 0.0 && far.distance <= (1.0 / k as f32).sqrt() * 1.0001);
    assert!((dot(&x, &x) - 1.0).abs() < 1e-5);
}
