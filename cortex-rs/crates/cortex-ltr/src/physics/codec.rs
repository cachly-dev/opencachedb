//! Hadamard-Drehung, dann 1 oder 2 Bit je Dimension (RaBitQ, Gao und Long 2024; mehr Bits: Gao u. a. 2025).
//!
//! ```text
//! r = R(x − c)          Vektor x der Laenge 1, Mitte c, Drehung R
//! l ∈ {±1} bzw. {±1, ±3}      Stufen, so gewaehlt, dass cos(r, l) gross ist
//! <x, q> ~ <c, q> + <l, Rq> · |r|² / <r, l>
//! ```
//!
//! `<c, q>` haengt nicht vom Dokument ab. Im MaxSim verschiebt es alle Kandidaten gleich und faellt fuer die Ordnung weg.
//! Der relative Fehler ist `√((1−a²)/a²)/√(D−1)` mit `a = cos(r, l)`: rund 0,039 bei 1 Bit, 0,019 bei 2 Bit (D = 384).
//!
//! Speicher je Token: 96 Byte Stufen und 4 Byte Faktor.

use super::simd::{Simd, BLOCK, DIM, LANES, PACKED};
use crate::multivec::Quantizer;
use cortex_ben::dot;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bits {
    /// Zur Kontrolle: gleicher Weg und gleicher Speicher, aber nur die Stufen ±3.
    One,
    Two,
}

/// Legt Drehung, Mitte und Bits fest. Frage und Dokument brauchen denselben.
#[derive(Clone, Debug)]
pub struct Codec {
    turn: Option<Quantizer>,
    center: Vec<f32>,
    bits: Bits,
}

pub(crate) type Code = ([u8; PACKED], f32);

impl Codec {
    /// `center` leer: keine Mitte. `None` bei falscher Breite oder einer Zahl, die nicht endlich ist.
    pub fn new(bits: Bits, rotate: bool, center: &[f32]) -> Option<Self> {
        if !(center.is_empty() || center.len() == DIM) || center.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let mut c = center.to_vec();
        c.resize(DIM, 0.0);
        let turn = if rotate {
            Some(Quantizer::new(DIM, 1, &[])?)
        } else {
            None
        };
        Some(Self { turn, center: c, bits })
    }

    fn turned(&self, v: &mut [f32]) {
        if let Some(t) = &self.turn {
            t.rotate(v);
        }
    }

    /// `None` bei falscher Breite oder einer Zahl, die nicht endlich ist. Ein Vektor in der Mitte bekommt den Faktor 0.
    pub(crate) fn encode(&self, x: &[f32]) -> Option<Code> {
        if x.len() != DIM || x.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let mut r: Vec<f32> = x.iter().zip(&self.center).map(|(a, b)| a - b).collect();
        self.turned(&mut r);
        let norm = dot(&r, &r);
        let mut out = [0u8; PACKED];
        if norm.is_nan() || norm < 1e-12 || norm.is_infinite() {
            return Some((out, 0.0));
        }
        let sigma = (norm / DIM as f32).sqrt();
        let level = |x: f32, t: f32| -> f32 {
            let far = self.bits == Bits::One || x.abs() > t;
            (if far { 3.0f32 } else { 1.0 }).copysign(x)
        };
        // Schwelle zwischen ±1 und ±3 je Vektor suchen; fuer Normalverteilung liegt sie bei 0,98·sigma.
        let near = |t: f32| {
            let (mut a, mut b) = (0.0f32, 0.0f32);
            for &x in &r {
                let l = level(x, t);
                a += x * l;
                b += l * l;
            }
            (a * a / b, a)
        };
        let steps = if self.bits == Bits::One { 1 } else { 9 };
        let grid = (0..steps).map(|k| sigma * (0.7 + 0.07 * k as f32));
        let (t, (_, along)) = grid
            .map(|t| (t, near(t)))
            .max_by(|a, b| a.1 .0.total_cmp(&b.1 .0))
            .expect("mindestens eine Schwelle");
        for (o, four) in out.iter_mut().zip(r.chunks_exact(4)) {
            for (i, &x) in four.iter().enumerate() {
                let u = ((level(x, t) + 3.0) / 2.0) as u8;
                *o |= u << (2 * i);
            }
        }
        Some((out, norm / along))
    }

    /// Dreht und rundet auf -127..=127; dazu der Schritt.
    fn eight(&self, t: &[f32]) -> (impl Iterator<Item = i8>, f32) {
        let mut q = t.to_vec();
        self.turned(&mut q);
        let top = q.iter().fold(0.0f32, |a, x| a.max(x.abs()));
        let k = if top > 0.0 { 127.0 / top } else { 0.0 };
        (q.into_iter().map(move |x| (x * k).round() as i8), top / 127.0)
    }

    /// `None` bei falscher Breite oder einer Zahl, die nicht endlich ist.
    pub(crate) fn single(&self, t: &[f32]) -> Option<Single> {
        if t.len() != DIM || t.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let (it, step) = self.eight(t);
        let mut v = [0i8; DIM];
        v.iter_mut().zip(it).for_each(|(o, x)| *o = x);
        let sum = v.iter().map(|&x| i32::from(x)).sum();
        Some(Single { v, step, sum })
    }

    /// Token einer Frage, zeilenweise. `None` bei falscher Breite oder einer Zahl, die nicht endlich ist.
    pub fn ask(&self, tokens: &[f32]) -> Option<Asked> {
        if !tokens.len().is_multiple_of(DIM) || tokens.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let n = tokens.len() / DIM;
        let blocks = n.div_ceil(LANES);
        let mut a = Asked {
            lanes: vec![0; blocks * BLOCK],
            step: vec![0.0; blocks * LANES],
            sum: vec![0; blocks * LANES],
            n,
        };
        for (j, t) in tokens.chunks_exact(DIM).enumerate() {
            let (q, step) = self.eight(t);
            let block = &mut a.lanes[j / LANES * BLOCK..][..BLOCK];
            for (i, v) in q.enumerate() {
                block[i / 4 * 4 * LANES + 4 * (j % LANES) + i % 4] = v;
                a.sum[j] += i32::from(v);
            }
            a.step[j] = step;
        }
        Some(a)
    }
}

/// Eine zerlegte Frage in 8 Bit.
pub struct Asked {
    lanes: Vec<i8>,
    step: Vec<f32>,
    sum: Vec<i32>,
    n: usize,
}

impl Asked {
    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
}

/// Ein einzelner Fragevektor in 8 Bit, in gewoehnlicher Folge.
pub(crate) struct Single {
    v: [i8; DIM],
    step: f32,
    sum: i32,
}

impl Single {
    /// Schaetzung von `<q, x>`; der Codec darf keine Mitte haben.
    pub(crate) fn cos(&self, simd: Simd, code: &[u8; PACKED], k: f32) -> f32 {
        // Stufe = 2·code − 3
        (2 * simd.dot(code, &self.v) - 3 * self.sum) as f32 * (self.step * k)
    }
}

/// Tokenvektoren aller Texte eines Mandanten, Nummern in der Reihenfolge von [`TokenStore::push`].
#[derive(Default)]
pub struct TokenStore {
    codes: Vec<[u8; PACKED]>,
    scale: Vec<f32>,
    ends: Vec<u32>,
}

/// Puffer fuer [`TokenStore::maxsim`], je Thread einer.
#[derive(Default)]
pub struct Buffers {
    raw: Vec<i32>,
    best: Vec<f32>,
}

impl TokenStore {
    /// Haengt einen Text an, Token zeilenweise. `None` (und nichts angehaengt) bei einer kaputten Zeile.
    pub fn push(&mut self, codec: &Codec, tokens: &[f32]) -> Option<u32> {
        if !tokens.len().is_multiple_of(DIM) {
            return None;
        }
        let rows = tokens
            .chunks_exact(DIM)
            .map(|t| codec.encode(t))
            .collect::<Option<Vec<_>>>()?;
        for (c, k) in rows {
            self.codes.push(c);
            self.scale.push(k);
        }
        self.ends.push(self.codes.len() as u32);
        Some(self.ends.len() as u32 - 1)
    }

    pub fn len(&self) -> usize {
        self.ends.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// Nutzdaten in Bytes.
    pub fn bytes(&self) -> usize {
        self.codes.len() * (PACKED + 4) + 4 * self.ends.len()
    }

    /// Mittel ueber die Fragetoken vom besten Dokument-Token. 0 bei leerer Frage oder leerem Text.
    pub fn maxsim(&self, simd: Simd, q: &Asked, unit: u32, b: &mut Buffers) -> f32 {
        let u = unit as usize;
        let from = if u == 0 { 0 } else { self.ends[u - 1] as usize };
        let to = self.ends[u] as usize;
        if q.is_empty() || from == to {
            return 0.0;
        }
        b.best.clear();
        b.best.resize(q.step.len(), f32::NEG_INFINITY);
        b.raw.resize(q.step.len(), 0);
        for (code, &k) in self.codes[from..to].iter().zip(&self.scale[from..to]) {
            simd.dots(code, &q.lanes, &mut b.raw);
            // Der Faktor der Frage haengt nicht vom Dokument ab und kommt erst ganz am Ende dazu.
            for ((best, &r), &s) in b.best.iter_mut().zip(&b.raw).zip(&q.sum) {
                let v = (2 * r - 3 * s) as f32 * k;
                *best = if v > *best { v } else { *best };
            }
        }
        let all: f32 = b.best[..q.n].iter().zip(&q.step).map(|(v, s)| v * s).sum();
        all / q.n as f32
    }
}
