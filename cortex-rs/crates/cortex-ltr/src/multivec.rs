//! Mehrere 1-Bit-Vektoren je Text (RaBitQ, Gao und Long 2024) und MaxSim darueber.
//!
//! Ein Text bekommt hoechstens [`MAX_PARTS`] Teilvektoren, je einer fuer einen Abschnitt. Gespeichert werden nur
//! Vorzeichen nach einer festen Drehung und zwei Zahlen je Teil: bei 384 Dimensionen 56 Bytes statt 1 536.
//! Die Frage bleibt genauer (4 Bit je Dimension), sie wird nicht gespeichert.
//!
//! ```text
//! d = R(o - c)          Text o, Mitte c, Drehung R
//! <o, q> ~ <o, c> - |c|² + <q, c> + |d|² / Σ|d_i| · Σ sgn(d_i)·R(q - c)_i
//! ```
//!
//! Die letzte Summe sind Und-Verknuepfungen und gezaehlte Bits. Der Schaetzer ist ueber die Drehung im Mittel richtig;
//! sein Fehler faellt mit `1/√dim`. Die Mitte `c` darf null sein, dann ist der Fehler groesser.

use crate::features::{Candidate, Corpus};
use cortex_ben::dot;

/// Mehr Teile je Text nimmt [`Quantizer::encode`] nicht an.
pub const MAX_PARTS: usize = 8;
/// Bits je Dimension der Frage.
const PLANES: usize = 4;
const ROUNDS: usize = 4;

/// Feste orthogonale Drehung (Vorzeichen und schnelle Hadamard-Transformation) und die Mitte der Vektoren.
#[derive(Debug, Clone)]
pub struct Quantizer {
    dim: usize,
    flips: Vec<f32>,
    /// Gedrehte Mitte.
    center: Vec<f32>,
    center_sq: f32,
}

/// Teilvektoren eines Textes.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Parts {
    bits: Vec<u64>,
    /// Je Teil Faktor und Versatz.
    fit: Vec<[f32; 2]>,
}

impl Parts {
    pub fn len(&self) -> usize {
        self.fit.len()
    }

    pub fn is_empty(&self) -> bool {
        self.fit.is_empty()
    }

    /// Nutzdaten in Bytes, ohne die Verwaltung der beiden `Vec`.
    pub fn bytes(&self) -> usize {
        8 * self.bits.len() + 8 * self.fit.len()
    }
}

struct Row {
    planes: Vec<u64>,
    low: f32,
    step: f32,
    /// Summe der gerundeten Werte.
    sum: f32,
    /// `<q, c>`
    shift: f32,
}

/// Vektoren einer Frage: einer je Token, zuletzt ihr Mittel.
pub struct QueryParts {
    dim: usize,
    rows: Vec<Row>,
}

fn unit(v: &[f32]) -> Option<Vec<f32>> {
    let n = dot(v, v).sqrt();
    (n.is_finite() && n > 1e-9).then(|| v.iter().map(|x| x / n).collect())
}

fn hadamard(v: &mut [f32]) {
    let n = v.len();
    let mut h = 1;
    while h < n {
        for pair in v.chunks_exact_mut(2 * h) {
            let (a, b) = pair.split_at_mut(h);
            for (x, y) in a.iter_mut().zip(b) {
                (*x, *y) = (*x + *y, *x - *y);
            }
        }
        h *= 2;
    }
    let k = 1.0 / (n as f32).sqrt();
    v.iter_mut().for_each(|x| *x *= k);
}

impl Quantizer {
    /// `center`: mittlerer Einheitsvektor eines Textbestands, oder leer fuer null. Gleicher Keim, gleiche Drehung.
    /// `None`, wenn `dim` kein Vielfaches von 64 ist oder die Mitte nicht passt.
    pub fn new(dim: usize, seed: u64, center: &[f32]) -> Option<Self> {
        if dim == 0 || !dim.is_multiple_of(64) || !(center.is_empty() || center.len() == dim) {
            return None;
        }
        if center.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let mut z = seed;
        let mut flip = || {
            z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            if z >> 63 == 0 {
                1.0
            } else {
                -1.0
            }
        };
        let mut q = Self {
            dim,
            flips: (0..ROUNDS * dim).map(|_| flip()).collect(),
            center: Vec::new(),
            center_sq: dot(center, center),
        };
        let mut c = center.to_vec();
        c.resize(dim, 0.0);
        q.rotate(&mut c);
        q.center = c;
        Some(q)
    }

    /// Hadamard braucht Zweierpotenzen: abwechselnd die ersten und die letzten `2^k` Dimensionen, das mischt alle.
    pub(crate) fn rotate(&self, v: &mut [f32]) {
        let block = 1usize << self.dim.ilog2();
        for (r, flips) in self.flips.chunks_exact(self.dim).enumerate() {
            v.iter_mut().zip(flips).for_each(|(x, f)| *x *= f);
            let from = if r % 2 == 0 { 0 } else { self.dim - block };
            hadamard(&mut v[from..from + block]);
        }
    }

    /// Dreht einen Vektor der Laenge 1 und zieht die Mitte ab. Dazu `<v, c>`.
    fn place(&self, v: &[f32]) -> Option<(Vec<f32>, f32)> {
        let mut v = unit(v)?;
        self.rotate(&mut v);
        let near = dot(&v, &self.center);
        v.iter_mut().zip(&self.center).for_each(|(x, c)| *x -= c);
        Some((v, near))
    }

    /// Zeilenweise Teilvektoren eines Textes, hoechstens [`MAX_PARTS`]. Laenge egal, sie werden normiert.
    /// `None` bei falscher Breite, zu vielen Zeilen oder einer Zeile ohne Richtung.
    pub fn encode(&self, rows: &[f32]) -> Option<Parts> {
        if !rows.len().is_multiple_of(self.dim) || rows.len() / self.dim > MAX_PARTS {
            return None;
        }
        let mut out = Parts::default();
        for row in rows.chunks_exact(self.dim) {
            let (d, near) = self.place(row)?;
            for w in d.as_chunks::<64>().0 {
                let word = w.iter().enumerate();
                out.bits.push(word.fold(0, |a, (i, x)| a | (u64::from(*x > 0.0) << i)));
            }
            let l1: f32 = d.iter().map(|x| x.abs()).sum();
            out.fit.push([dot(&d, &d) / l1.max(1e-9), near - self.center_sq]);
        }
        Some(out)
    }

    /// Token einer Frage, zeilenweise. Haengt das normierte Mittel als letzte Zeile an.
    pub fn query(&self, tokens: &[f32]) -> Option<QueryParts> {
        if tokens.is_empty() || !tokens.len().is_multiple_of(self.dim) {
            return None;
        }
        let mut mean = vec![0.0f32; self.dim];
        for t in tokens.chunks_exact(self.dim) {
            mean.iter_mut().zip(unit(t)?).for_each(|(m, x)| *m += x);
        }
        let rows = tokens.chunks_exact(self.dim).chain([&mean[..]]);
        let rows = rows.map(|r| self.row(r)).collect::<Option<Vec<_>>>()?;
        Some(QueryParts { dim: self.dim, rows })
    }

    fn row(&self, v: &[f32]) -> Option<Row> {
        let (p, shift) = self.place(v)?;
        let (low, high) = p.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        let top = (1u32 << PLANES) - 1;
        let step = ((high - low) / top as f32).max(1e-12);
        let words = self.dim / 64;
        let (mut planes, mut sum) = (vec![0u64; PLANES * words], 0u32);
        for (i, x) in p.iter().enumerate() {
            let u = (((x - low) / step).round() as u32).min(top);
            sum += u;
            for b in 0..PLANES {
                planes[b * words + i / 64] |= u64::from(u >> b & 1) << (i % 64);
            }
        }
        Some(Row {
            planes,
            low,
            step,
            sum: sum as f32,
            shift,
        })
    }
}

impl QueryParts {
    /// Zahl der Token, ohne das Mittel.
    pub fn tokens(&self) -> usize {
        self.rows.len() - 1
    }

    /// Geschaetzter Kosinus zwischen Zeile `r` und jedem Teil; der groesste und das Mittel.
    fn best(&self, r: usize, parts: &Parts) -> (f32, f32) {
        let (q, words) = (&self.rows[r], self.dim / 64);
        let (mut top, mut all) = (f32::NEG_INFINITY, 0.0);
        for (bits, [gain, bias]) in parts.bits.chunks_exact(words).zip(&parts.fit) {
            let ones: u32 = bits.iter().map(|w| w.count_ones()).sum();
            let mut hit = 0u32;
            for (b, plane) in q.planes.chunks_exact(words).enumerate() {
                let n: u32 = plane.iter().zip(bits).map(|(x, y)| (x & y).count_ones()).sum();
                hit += n << b;
            }
            let signed = q.low * (2.0 * ones as f32 - self.dim as f32) + q.step * (2.0 * hit as f32 - q.sum);
            let s = bias + q.shift + gain * signed;
            top = top.max(s);
            all += s;
        }
        (top, all / parts.len() as f32)
    }
}

/// Merkmale aus den Teilvektoren.
pub const N_MULTI: usize = 8;

pub const MULTI: [&str; N_MULTI] = [
    "mv_max",        // bester Teil gegen das Mittel der Frage
    "mv_max_rel",    // dasselbe, auf 0..1 im Pool
    "mv_rr",         // 1 / Rang nach mv_max
    "mv_focus",      // bester Teil minus Mittel der Teile: steht die Antwort an EINER Stelle?
    "mv_maxsim",     // je Fragetoken der beste Teil, gemittelt
    "mv_maxsim_rel", // dasselbe, auf 0..1 im Pool
    "mv_near",       // bester direkter Nachbar im Pool, auf 0..1; ohne Nachbarn 0
    "mv_session",    // bester Kandidat derselben Sitzung, auf 0..1
];

impl Corpus {
    /// [`N_MULTI`] Werte je Kandidat. `parts` in der Reihenfolge von `cands`; ein Text ohne Teile zaehlt wie der
    /// schlechteste im Pool. `None`, wenn die Laengen nicht passen.
    pub fn multi(&self, q: &QueryParts, parts: &[&Parts], cands: &[Candidate]) -> Option<Vec<f32>> {
        let n = cands.len();
        if parts.len() != n || parts.iter().any(|p| p.bits.len() != p.len() * q.dim / 64) {
            return None;
        }
        let m = q.tokens();
        let (mut top, mut focus, mut sim) = (vec![f32::NAN; n], vec![0.0; n], vec![f32::NAN; n]);
        for (i, p) in parts.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
            let (a, mean) = q.best(m, p);
            (top[i], focus[i]) = (a, a - mean);
            sim[i] = (0..m).map(|r| q.best(r, p).0).sum::<f32>() / m as f32;
        }
        for v in [&mut top, &mut sim] {
            let low = v.iter().copied().fold(f32::INFINITY, f32::min);
            let low = if low.is_finite() { low } else { 0.0 };
            v.iter_mut().filter(|x| x.is_nan()).for_each(|x| *x = low);
        }
        let (top_rel, sim_rel) = (crate::fusion::spread(&top), crate::fusion::spread(&sim));
        let mut by: Vec<usize> = (0..n).collect();
        by.sort_by(|&a, &b| top[b].total_cmp(&top[a]).then(a.cmp(&b)));
        let mut rr = vec![0.0; n];
        by.iter().enumerate().for_each(|(r, &i)| rr[i] = 1.0 / (r as f32 + 1.0));
        let at = |i: usize| {
            let u = &self.units[cands[i].unit as usize];
            (u.session, u.place)
        };
        let mut out = Vec::with_capacity(n * N_MULTI);
        for i in 0..n {
            let (session, place) = at(i);
            let (mut near, mut same) = (0.0f32, 0.0f32);
            for (j, &rel) in top_rel.iter().enumerate() {
                let (s, p) = at(j);
                if s == session {
                    same = same.max(rel);
                    if p.abs_diff(place) == 1 {
                        near = near.max(rel);
                    }
                }
            }
            out.extend([top[i], top_rel[i], rr[i], focus[i], sim[i], sim_rel[i], near, same]);
        }
        Some(out)
    }
}
