//! Bilinearer Kernel niedrigen Rangs ueber standardisierte Merkmale z:
//!
//!   s(z) = w . z + sum_{r=1..R} (a_r . z) (b_r . z)
//!
//! Das ist die lineare Form plus eine quadratische Form z' M z mit M = sum a_r b_r' vom Rang <= R:
//! alle paarweisen Wechselwirkungen mit (2R + 1) F statt F^2 Gewichten. Gelernt wird mit der
//! listenweisen Kreuzentropie (ListNet, Cao u. a. 2007) und Adam. Eigene Umsetzung.

use crate::gbdt::{TrainSet, MAX_POINT};
use std::fmt::Write;

#[derive(Debug, Clone, Copy)]
pub struct BilinearParams {
    pub rank: usize,
    pub epochs: usize,
    pub learning_rate: f64,
    pub batch: usize,
    pub l2: f64,
    pub seed: u64,
}

impl Default for BilinearParams {
    fn default() -> Self {
        Self {
            rank: 4,
            epochs: 8,
            learning_rate: 0.005,
            batch: 16,
            l2: 1e-4,
            seed: 1,
        }
    }
}

/// Standardisierte Werte werden hier gekappt: ein Ausreisser darf quadratisch nicht alles ueberstimmen.
pub(crate) const CLIP: f32 = 4.0;

#[derive(Debug, Clone, PartialEq)]
pub struct Bilinear {
    mean: Vec<f32>,
    inv_std: Vec<f32>,
    /// w, dann je Rang a_r und b_r, alle der Laenge F.
    p: Vec<f32>,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Bilinear {
    pub fn n_features(&self) -> usize {
        self.mean.len()
    }

    pub fn rank(&self) -> usize {
        (self.p.len() / self.n_features() - 1) / 2
    }

    pub(crate) fn scale(&self, x: &[f32], z: &mut [f32]) {
        for (i, v) in z.iter_mut().enumerate() {
            let t = (x[i] - self.mean[i]) * self.inv_std[i];
            // NaN zaehlt als Mittelwert
            *v = if t.is_nan() { 0.0 } else { t.clamp(-CLIP, CLIP) };
        }
    }

    pub(crate) fn eval(&self, z: &[f32]) -> f32 {
        let mut it = self.p.chunks_exact(z.len());
        let mut s = dot(it.next().unwrap_or(&[]), z);
        while let (Some(a), Some(b)) = (it.next(), it.next()) {
            s += dot(a, z) * dot(b, z);
        }
        s
    }

    /// Wie `scale` und `eval` fuer acht Zeilen zugleich: dieselben Additionen in derselben Folge, also bitgleich.
    #[cfg(feature = "experimental-storage-native-rerank")]
    pub(crate) fn eval8<const F: usize>(&self, rows: [&[f32; F]; 8]) -> [f32; 8] {
        assert_eq!(F, self.n_features(), "Merkmalszahl passt nicht zum Modell");
        let mut z = [[0.0f32; 8]; F];
        for (i, z) in z.iter_mut().enumerate() {
            for (v, row) in z.iter_mut().zip(rows) {
                let t = (row[i] - self.mean[i]) * self.inv_std[i];
                *v = if t.is_nan() { 0.0 } else { t.clamp(-CLIP, CLIP) };
            }
        }
        let dot = |w: &[f32]| {
            // `sum` beginnt bei -0.0.
            let mut acc = [-0.0f32; 8];
            for (w, z) in w.iter().zip(&z) {
                (0..8).for_each(|l| acc[l] += w * z[l]);
            }
            acc
        };
        let mut it = self.p.chunks_exact(F);
        let mut s = dot(it.next().unwrap_or(&[]));
        while let (Some(a), Some(b)) = (it.next(), it.next()) {
            let (a, b) = (dot(a), dot(b));
            (0..8).for_each(|l| s[l] += a[l] * b[l]);
        }
        s
    }

    /// Ein Punkt je Zeile. Panik, wenn `x` keine ganze Zahl von Zeilen enthaelt.
    pub fn score(&self, x: &[f32], out: &mut Vec<f32>) {
        let f = self.n_features();
        assert_eq!(x.len() % f, 0, "Merkmalszahl passt nicht zum Modell");
        let mut z = vec![0.0; f];
        out.clear();
        for row in x.chunks_exact(f) {
            self.scale(row, &mut z);
            out.push(self.eval(&z));
        }
    }

    /// Ein Modell, dessen Punkt der Mittelwert der Punkte beider ist. Die Raenge addieren sich, Zeit und Groesse sind die
    /// eines einzelnen Modells dieses Rangs. `None`, wenn beide nicht auf denselben Zeilen standardisiert wurden.
    pub fn blend(&self, other: &Self) -> Option<Self> {
        if self.mean != other.mean || self.inv_std != other.inv_std {
            return None;
        }
        let f = self.n_features();
        let mut p: Vec<f32> = self.p[..f].iter().zip(&other.p).map(|(a, b)| 0.5 * (a + b)).collect();
        for m in [self, other] {
            // Je Rang (a . z)(b . z): der Faktor kommt nur an a.
            for (i, half) in m.p[f..].chunks_exact(f).enumerate() {
                let k = if i % 2 == 0 { 0.5 } else { 1.0 };
                p.extend(half.iter().map(|v| k * v));
            }
        }
        Some(Self {
            mean: self.mean.clone(),
            inv_std: self.inv_std.clone(),
            p,
        })
    }

    /// Textform; Gleitkommazahlen als Bitmuster, also verlustfrei.
    pub fn to_text(&self) -> String {
        let mut s = format!("cortex-ltr-bilinear 1 {} {}\n", self.n_features(), self.rank());
        for v in self.mean.iter().chain(&self.inv_std).chain(&self.p) {
            let _ = writeln!(s, "{:08x}", v.to_bits());
        }
        s
    }

    pub fn from_text(s: &str) -> Result<Self, String> {
        let mut lines = s.lines();
        let head: Vec<&str> = lines.next().unwrap_or("").split(' ').collect();
        let ["cortex-ltr-bilinear", "1", f, r] = head[..] else {
            return Err("kein bilineares cortex-ltr-Modell der Fassung 1".into());
        };
        let small = |t: &str| {
            t.parse::<usize>()
                .ok()
                .filter(|n| *n <= 4096)
                .ok_or("Zahl bis 4096 erwartet")
        };
        let (f, r) = (small(f)?, small(r)?);
        let v: Vec<f32> = lines
            .map(|l| {
                u32::from_str_radix(l, 16)
                    .map(f32::from_bits)
                    .ok()
                    .filter(|v| v.is_finite())
            })
            .collect::<Option<_>>()
            .ok_or("Bitmuster einer endlichen Zahl erwartet")?;
        if f == 0 || v.len() != f * (2 * r + 3) {
            return Err("falsche Zahl von Gewichten".into());
        }
        // |z| <= CLIP, also ist das die groesste Zahl, die beim Bewerten auftreten kann.
        let most: Vec<f64> = (v[2 * f..].chunks_exact(f))
            .map(|c| c.iter().map(|w| f64::from(w.abs()) * f64::from(CLIP)).sum())
            .collect();
        let pairs: f64 = most[1..].as_chunks::<2>().0.iter().map(|ab| ab[0] * ab[1]).sum();
        if most.iter().sum::<f64>() + pairs > MAX_POINT {
            return Err("Gewichte zu gross: der Punkt liefe ueber".into());
        }
        Ok(Self {
            mean: v[..f].to_vec(),
            inv_std: v[f..2 * f].to_vec(),
            p: v[2 * f..].to_vec(),
        })
    }
}

/// Fester Keim: gleiche Eingabe auf gleicher Plattform, gleiches Modell.
pub fn train_bilinear(set: &TrainSet, p: &BilinearParams) -> Bilinear {
    let (f, n) = (set.n_features, set.gain.len());
    assert!(n > 0 && set.x.len() == n * f && set.groups.last() == Some(&n));
    assert!(p.batch > 0 && set.groups.len() == set.weight.len());
    // Kaputte Zellen zaehlen nicht mit: eine einzige machte sonst das Merkmal wertlos und das Modell unladbar.
    let (mut mean, mut var, mut seen) = (vec![0.0f64; f], vec![0.0f64; f], vec![0.0f64; f]);
    let whole = || set.x.iter().enumerate().filter(|(_, x)| x.is_finite());
    whole().for_each(|(i, _)| seen[i % f] += 1.0);
    whole().for_each(|(i, x)| mean[i % f] += *x as f64 / seen[i % f]);
    whole().for_each(|(i, x)| var[i % f] += (*x as f64 - mean[i % f]).powi(2) / seen[i % f]);
    let inv = |v: &f64| if *v > 1e-12 { (1.0 / v.sqrt()) as f32 } else { 0.0 };
    let mut z = p.seed;
    let mut next = move || {
        z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        z >> 33
    };
    let len = f * (2 * p.rank + 1);
    let mut start = vec![0.0f32; len];
    // w beginnt bei 0; a und b brauchen kleine Zufallswerte, sonst ist der Gradient dort 0.
    start[f..]
        .iter_mut()
        .for_each(|v| *v = 0.1 * (next() as f32 / (1u64 << 31) as f32 - 0.5));
    let mut m = Bilinear {
        mean: mean.iter().map(|&v| v as f32).collect(),
        inv_std: var.iter().map(inv).collect(),
        p: start,
    };
    let mut x = vec![0.0f32; n * f];
    for (row, z) in set.x.chunks_exact(f).zip(x.chunks_exact_mut(f)) {
        m.scale(row, z);
    }
    // Nur Fragen, in denen es etwas zu ordnen gibt.
    let from = |g: usize| if g == 0 { 0 } else { set.groups[g - 1] };
    let mut use_g: Vec<usize> = (0..set.groups.len())
        .filter(|&g| {
            let y = &set.gain[from(g)..set.groups[g]];
            y.iter().any(|&v| v > 0.0) && y.iter().any(|v| *v != y[0])
        })
        .collect();
    let steps = p.epochs * use_g.len().div_ceil(p.batch);
    let (mut m1, mut m2, mut t) = (vec![0.0f64; len], vec![0.0f64; len], 0usize);
    let mut grad = vec![0.0f64; len];
    for _ in 0..p.epochs {
        for i in (1..use_g.len()).rev() {
            use_g.swap(i, next() as usize % (i + 1));
        }
        for batch in use_g.chunks(p.batch) {
            grad.iter_mut().zip(&m.p).for_each(|(g, v)| *g = p.l2 * *v as f64);
            for &g in batch {
                let rows = &x[from(g) * f..set.groups[g] * f];
                let y = &set.gain[from(g)..set.groups[g]];
                let s: Vec<f64> = rows.chunks_exact(f).map(|z| m.eval(z) as f64).collect();
                let top = s.iter().copied().fold(f64::MIN, f64::max);
                let e: Vec<f64> = s.iter().map(|v| (v - top).exp()).collect();
                let (se, sy) = (e.iter().sum::<f64>(), y.iter().map(|v| *v as f64).sum::<f64>());
                for (i, z) in rows.chunks_exact(f).enumerate() {
                    let d = set.weight[g] as f64 * (e[i] / se - y[i] as f64 / sy) / batch.len() as f64;
                    let mut add = |at: usize, c: f64| {
                        grad[at..at + f]
                            .iter_mut()
                            .zip(z)
                            .for_each(|(g, v)| *g += c * *v as f64);
                    };
                    add(0, d);
                    for r in 0..p.rank {
                        let (a, b) = (f * (2 * r + 1), f * (2 * r + 2));
                        add(a, d * dot(&m.p[b..b + f], z) as f64);
                        add(b, d * dot(&m.p[a..a + f], z) as f64);
                    }
                }
            }
            let lr = p.learning_rate * (1.0 - t as f64 / steps as f64);
            t += 1;
            let (c1, c2) = (1.0 - 0.9f64.powi(t as i32), 1.0 - 0.999f64.powi(t as i32));
            for i in 0..len {
                m1[i] = 0.9 * m1[i] + 0.1 * grad[i];
                m2[i] = 0.999 * m2[i] + 0.001 * grad[i] * grad[i];
                m.p[i] -= (lr * (m1[i] / c1) / ((m2[i] / c2).sqrt() + 1e-8)) as f32;
            }
        }
    }
    m
}

/// Lernt eine lineare und eine bilineare Fassung auf denselben Zeilen und mittelt sie ([`Bilinear::blend`]).
///
/// Die bilineare trifft den Bestand besser, auf dem sie lernt, die lineare uebertraegt sich besser auf fremde. Das
/// Mittel lag auf sieben Datensaetzen, die das Modell nie gesehen hatte, vor beiden.
pub fn train_blend(set: &TrainSet, p: &BilinearParams) -> Bilinear {
    let line = train_bilinear(set, &BilinearParams { rank: 0, ..*p });
    let both = line.blend(&train_bilinear(set, p));
    both.expect("gleiche Zeilen, gleiche Standardisierung")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Relevant ist die Zeile mit dem groessten Produkt x0 * x1: linear nicht zu loesen.
    fn fit(rank: usize) -> (Bilinear, f64) {
        let (mut x, mut g, mut e, mut z) = (vec![], vec![], vec![], 3u64);
        let mut rnd = || {
            z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (z >> 33) as f32 / (1u64 << 31) as f32 * 2.0 - 1.0
        };
        for _ in 0..400 {
            let rows: Vec<[f32; 3]> = (0..8).map(|_| [rnd(), rnd(), rnd()]).collect();
            let best = rows.iter().map(|r| r[0] * r[1]).fold(f32::MIN, f32::max);
            rows.iter().for_each(|r| {
                x.extend(r);
                g.push((r[0] * r[1] == best) as u8 as f32);
            });
            e.push(g.len());
        }
        let w = vec![1.0; e.len()];
        let set = TrainSet {
            x: &x,
            n_features: 3,
            gain: &g,
            groups: &e,
            weight: &w,
        };
        let m = train_bilinear(
            &set,
            &BilinearParams {
                rank,
                epochs: 30,
                learning_rate: 0.03,
                ..Default::default()
            },
        );
        let mut s = vec![];
        m.score(&x, &mut s);
        let top = |c: &[f32]| (0..8).max_by(|&a, &b| c[a].total_cmp(&c[b])).unwrap();
        let ok = s.chunks(8).zip(g.chunks(8)).filter(|(s, g)| g[top(s)] == 1.0).count();
        (m, ok as f64 / 400.0)
    }

    #[test]
    fn learns_a_product_that_a_linear_model_cannot() {
        let (lin, bil) = (fit(0).1, fit(2).1);
        assert!(bil > 0.9, "{bil}");
        assert!(lin < 0.35, "{lin}");
    }

    #[test]
    fn a_blend_scores_the_mean_of_its_parts() {
        let (a, b) = (fit(0).0, fit(2).0);
        let m = a.blend(&b).unwrap();
        assert_eq!(m.rank(), 2);
        assert_eq!(Bilinear::from_text(&m.to_text()).unwrap(), m);
        let x = [0.3, -0.8, 0.1, -0.5, 0.9, 0.4];
        let score = |m: &Bilinear| {
            let mut s = vec![];
            m.score(&x, &mut s);
            s
        };
        for ((m, a), b) in score(&m).iter().zip(score(&a)).zip(score(&b)) {
            assert!((m - 0.5 * (a + b)).abs() < 1e-4);
        }
        let mut other = b.clone();
        other.mean[0] += 1.0;
        assert!(a.blend(&other).is_none(), "andere Standardisierung");
    }

    #[test]
    fn deterministic_round_trip_and_hostile_values() {
        let m = fit(2).0;
        assert_eq!(m, fit(2).0);
        assert_eq!(m.rank(), 2);
        assert_eq!(Bilinear::from_text(&m.to_text()).unwrap(), m);
        let mut s = vec![];
        m.score(&[f32::NAN, f32::INFINITY, -1e30], &mut s);
        assert!(s[0].is_finite());
        for bad in [
            "",
            "cortex-ltr-bilinear 1 0 0",
            "cortex-ltr-bilinear 1 1 0\n0",
            "cortex-ltr-bilinear 1 1 0\n0\n0\n7fc00000",
        ] {
            assert!(Bilinear::from_text(bad).is_err(), "{bad}");
        }
    }
}
