//! RaBitQ-Kern: 1 Bit je Dimension + 8 Byte je Vektor, Anfrage 4 Bit, ohne Datei-E/A.
//!
//! # Kodierung
//!
//! (`x` steht hier für den kodierten Vektor, mit Schwerpunkt also für `r`.)
//! `x' = P x` mit einer zufälligen orthogonalen Abbildung `P` ([`Rotation`]) auf
//! `D` Dimensionen (`dim`, aufgerundet auf ein Vielfaches von 128). Gespeichert werden
//!
//! * Bit `i` = `x'_i > 0`, also der Einheitsvektor `s = sign(x') / sqrt(D)`,
//! * `inv_a_sqrt_d = |x|^2 / sum|x'_i|`. Mit `a = <x/|x|, s>` ist das `|x| / (a sqrt(D))`,
//! * `gamma = |x| * sqrt(1 - a^2) / (a * sqrt(D - 1))`: Streuung des Schätzers je Einheit
//!   der zur Datenrichtung senkrechten Anfragelänge.
//!
//! # Schätzer
//!
//! `est = inv_a_sqrt_d * S`, `S = sum sign(x'_i) q'_i`, ist erwartungstreu für `<x, q>`
//! (über die Wahl von `P`).
//!
//! # 4-Bit-Anfrage ohne dritten Faktor
//!
//! Ein Raster `lo + step * u` braucht für `S` die Anzahl gesetzter Bits **je Vektor**,
//! also mehr als die 8 Byte. Hier liegt das Raster symmetrisch auf den ungeraden Zahlen:
//! `q'_i ≈ h * v_i`, `v_i ∈ {-15, -13, .., 15}`, `h = max|q'| / 15`. Die Summe über vier
//! Dimensionen ist gerade und höchstens 60 im Betrag, `(summe + 60) / 2 ∈ 0..=60` passt
//! also verlustfrei in ein Byte. Damit ist `sum sign * v = 2 acc - 15 D` exakt ganzzahlig,
//! die Tabelle selbst fügt **keinen** Fehler hinzu.
//!
//! # Schwerpunkt ohne dritten Faktor
//!
//! Embeddings liegen nicht um den Nullpunkt (bge-small: der Mittelwert hat Norm 0,86).
//! Kodiert man `x` selbst, geht fast der ganze Code für die gemeinsame Richtung drauf.
//! [`Frame::centered`] kodiert deshalb `r = x - c`. Für beliebiges `beta` gilt
//!
//! `<x, q> = <r, q - beta c> + beta <r, c> + <c, q>`.
//!
//! `<r, c>` hängt vom Vektor ab und wäre ein dritter Faktor. Für Einheitsvektoren ist
//! aber `<r, c> = (1 - |c|^2 - |r|^2) / 2`, und `|r|` steht schon in den 8 Byte:
//! `|r|^2 = D inv^2 - (D - 1) gamma^2`. `beta = <q, c> / |c|^2` macht `|q - beta c|`
//! und damit den Fehler am kleinsten.
//!
//! # Zwei verschiedene Schranken
//!
//! * [`RabitqQuery::numeric_error`] ist **hart**: `inv * (sum|q'_i - h v_i| + Rundung)`
//!   begrenzt den Abstand zum Schätzer mit ungerundeter Anfrage immer.
//! * Der Abstand des Schätzers zum wahren Skalarprodukt ist **statistisch**. Mit
//!   `t = <x, q>` streut er mit `gamma * sqrt(|q|^2 - t^2 / |x|^2)`; `gamma` allein ist
//!   keine garantierte Schranke. Weil die Streuung vom unbekannten `t` abhängt, wird nach
//!   `t` aufgelöst. Mit `k = eps^2 gamma^2 / |x|^2`:
//!
//!   `t_max = (est + sqrt(k (|x|^2 |q|^2 (1 + k) - est^2))) / (1 + k)`
//!
//!   Das ist für nahe Nachbarn deutlich enger als `est + eps * gamma * |q|`.

use crate::crc32::Crc32;
use crate::error::{Result, StoreError};
use crate::kernels::{self, BoundParams, BLOCK};
use crate::quant::Query;

/// Kantenlänge eines Hadamard-Blocks.
const H: usize = 128;
/// Größte kodierte Dimension (darüber liefe der `u16`-Akkumulator über).
pub const MAX_CODE_DIM: u32 = 4096;
/// Runden der Block-Hadamard-Rotation, die der Index benutzt.
pub const DEFAULT_ROUNDS: u32 = 3;
/// Fester Startwert der Vorzeichen: gleiche Eingabe, gleiche Datei.
pub const DEFAULT_SEED: u64 = 0xCAC1_7B17_0128_2026;

/// `dim`, aufgerundet auf ganze Hadamard-Blöcke.
pub fn code_dim(dim: u32) -> u32 {
    dim.div_ceil(H as u32) * H as u32
}

/// Bytes je Vektor: Code + zwei f32.
pub fn bytes_per_vector(dim: u32) -> u64 {
    u64::from(code_dim(dim)) / 8 + 8
}

struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Standardnormalverteilt (Box-Muller).
    fn gauss(&mut self) -> f64 {
        let u = ((self.next() >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
        let v = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

#[derive(Clone, Debug)]
enum Kind {
    Identity,
    Hadamard { signs: Vec<f32> },
    Dense { rows: Vec<f32> },
}

/// Orthogonale Abbildung von `dim` auf `code_dim` Dimensionen.
#[derive(Clone, Debug)]
pub struct Rotation {
    dim: usize,
    d: usize,
    kind: Kind,
}

impl Rotation {
    fn check(dim: u32) -> Result<(usize, usize)> {
        if !(2..=MAX_CODE_DIM).contains(&dim) {
            return Err(StoreError::InvalidInput("RaBitQ braucht dim in 2..=4096"));
        }
        Ok((dim as usize, code_dim(dim) as usize))
    }

    /// Die Rotation des Index.
    pub fn standard(dim: u32) -> Result<Rotation> {
        Rotation::hadamard(dim, DEFAULT_ROUNDS, DEFAULT_SEED)
    }

    /// `rounds`-mal: zufällige Vorzeichen, Hadamard je 128er-Block, Blöcke verschränken.
    ///
    /// Ohne Verschränken (eine Runde) bleibt die Energie jedes Blocks in ihrem Block;
    /// ab zwei Runden hängt jede Ausgabe von jeder Eingabe ab. Kosten `O(rounds * D * 7)`.
    pub fn hadamard(dim: u32, rounds: u32, seed: u64) -> Result<Rotation> {
        let (dim, d) = Rotation::check(dim)?;
        if rounds == 0 || rounds > 8 {
            return Err(StoreError::InvalidInput("Runden müssen in 1..=8 liegen"));
        }
        let mut r = SplitMix(seed);
        let mut signs = Vec::with_capacity(d * rounds as usize);
        while signs.len() < d * rounds as usize {
            let w = r.next();
            signs.extend((0..64).map(|i| if w >> i & 1 == 1 { 1.0f32 } else { -1.0 }));
        }
        Ok(Rotation {
            dim,
            d,
            kind: Kind::Hadamard { signs },
        })
    }

    /// Voll besetzte zufällige Orthogonalmatrix (Gram-Schmidt auf Normalverteilten).
    /// Nur als Vergleichsmaßstab: `D^2` f32 im Speicher, `O(D^2)` je Vektor.
    pub fn dense(dim: u32, seed: u64) -> Result<Rotation> {
        let (dim, d) = Rotation::check(dim)?;
        let mut r = SplitMix(seed);
        let mut m: Vec<Vec<f64>> = Vec::with_capacity(d);
        while m.len() < d {
            let mut v: Vec<f64> = (0..d).map(|_| r.gauss()).collect();
            // Zweimal, damit die Rundungsfehler der ersten Runde verschwinden.
            for _ in 0..2 {
                for u in &m {
                    let p: f64 = v.iter().zip(u).map(|(a, b)| a * b).sum();
                    v.iter_mut().zip(u).for_each(|(a, b)| *a -= p * b);
                }
            }
            let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if n > 1e-6 {
                v.iter_mut().for_each(|x| *x /= n);
                m.push(v);
            }
        }
        let rows = m.into_iter().flatten().map(|x| x as f32).collect();
        Ok(Rotation {
            dim,
            d,
            kind: Kind::Dense { rows },
        })
    }

    /// Keine Rotation (Vergleich: rohe Vorzeichen).
    pub fn identity(dim: u32) -> Result<Rotation> {
        let (dim, d) = Rotation::check(dim)?;
        Ok(Rotation {
            dim,
            d,
            kind: Kind::Identity,
        })
    }

    pub fn code_dim(&self) -> usize {
        self.d
    }

    /// `out = P v`. `out` und `tmp` haben Länge `code_dim`.
    fn apply(&self, v: &[f32], out: &mut [f32], tmp: &mut [f32]) {
        out[..self.dim].copy_from_slice(v);
        out[self.dim..].fill(0.0);
        match &self.kind {
            Kind::Identity => {}
            Kind::Hadamard { signs } => {
                let blocks = self.d / H;
                for s in signs.chunks_exact(self.d) {
                    out.iter_mut().zip(s).for_each(|(x, s)| *x *= s);
                    out.chunks_exact_mut(H).for_each(fwht);
                    if blocks > 1 {
                        for (b, blk) in out.chunks_exact(H).enumerate() {
                            for (i, &x) in blk.iter().enumerate() {
                                tmp[i * blocks + b] = x;
                            }
                        }
                        out.copy_from_slice(tmp);
                    }
                }
            }
            Kind::Dense { rows } => {
                tmp.copy_from_slice(out);
                for (o, row) in out.iter_mut().zip(rows.chunks_exact(self.d)) {
                    *o = row.iter().zip(tmp.iter()).map(|(a, b)| a * b).sum();
                }
            }
        }
    }

    /// `P v` als neuer Vektor.
    pub fn rotate(&self, v: &[f32]) -> Result<Vec<f32>> {
        if v.len() != self.dim {
            return Err(StoreError::InvalidInput("Vektorlänge != dim"));
        }
        let (mut out, mut tmp) = (vec![0.0; self.d], vec![0.0; self.d]);
        self.apply(v, &mut out, &mut tmp);
        Ok(out)
    }
}

/// Orthonormale Walsh-Hadamard-Transformation eines 128er-Blocks.
fn fwht(x: &mut [f32]) {
    let mut w = 1;
    while w < x.len() {
        for pair in x.chunks_exact_mut(2 * w) {
            let (a, b) = pair.split_at_mut(w);
            for (p, q) in a.iter_mut().zip(b) {
                let (s, d) = (*p + *q, *p - *q);
                *p = s;
                *q = d;
            }
        }
        w *= 2;
    }
    let n = 1.0 / (x.len() as f32).sqrt();
    x.iter_mut().for_each(|v| *v *= n);
}

/// Zulässige Abweichung von `|x|^2 = 1` für [`Frame::centered`] (int8-Rundung liegt um 0,001).
pub(crate) const UNIT_TOLERANCE: f64 = 0.005;

/// Bezugssystem der Codes: Rotation und Schwerpunkt. Anfrage und Codes müssen dasselbe benutzen.
#[derive(Clone, Debug)]
pub struct Frame {
    rot: Rotation,
    center: Option<Vec<f32>>,
    id: u32,
}

impl Frame {
    /// Ohne Schwerpunkt; für Vektoren beliebiger Länge.
    pub fn plain(rot: Rotation) -> Frame {
        Frame {
            rot,
            center: None,
            id: 0,
        }
    }

    /// Mit Schwerpunkt `c`; **nur für Einheitsvektoren** (der Encoder normiert sie nach).
    pub fn centered(rot: Rotation, c: &[f32]) -> Result<Frame> {
        if c.len() != rot.dim || !c.iter().all(|x| x.is_finite()) {
            return Err(StoreError::InvalidInput(
                "Schwerpunkt hat falsche Länge oder nicht endliche Werte",
            ));
        }
        if c.iter().all(|&x| x == 0.0) {
            return Ok(Frame::plain(rot));
        }
        let mut crc = Crc32::new();
        c.iter().for_each(|x| crc.update(&x.to_le_bytes()));
        Ok(Frame {
            rot,
            center: Some(c.to_vec()),
            id: crc.finish(),
        })
    }

    pub fn center(&self) -> Option<&[f32]> {
        self.center.as_deref()
    }

    pub fn code_dim(&self) -> usize {
        self.rot.d
    }

    /// Kennung des Schwerpunkts (0 = keiner), damit eine alte Anfrage nicht auf neue Codes trifft.
    pub(crate) fn id(&self) -> u32 {
        self.id
    }
}

pub(crate) fn norm2(v: &[f32]) -> f64 {
    v.iter().map(|&x| f64::from(x) * f64::from(x)).sum()
}

/// Die 8 Byte Metadaten je Vektor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Factors {
    pub inv_a_sqrt_d: f32,
    pub gamma: f32,
}

/// Kodiert Vektoren nacheinander, ohne je Vektor zu allokieren.
#[derive(Clone, Debug)]
pub struct Encoder {
    frame: Frame,
    rest: Vec<f32>,
    out: Vec<f32>,
    tmp: Vec<f32>,
}

impl Encoder {
    pub fn new(frame: Frame) -> Encoder {
        let d = frame.rot.d;
        Encoder {
            frame,
            rest: Vec::new(),
            out: vec![0.0; d],
            tmp: vec![0.0; d],
        }
    }

    /// Schreibt die Bitzeile nach `code` (`code_dim / 8` Bytes).
    /// Nullvektoren und Vektoren mit nicht endlichen Werten erhalten die Faktoren 0.
    pub fn encode(&mut self, v: &[f32], code: &mut [u8]) -> Result<Factors> {
        let rot = &self.frame.rot;
        if v.len() != rot.dim || code.len() != rot.d / 8 {
            return Err(StoreError::InvalidInput("Vektor- oder Codelänge passt nicht"));
        }
        match &self.frame.center {
            None => rot.apply(v, &mut self.out, &mut self.tmp),
            Some(c) => {
                let n = (1.0 / norm2(v).sqrt()) as f32;
                self.rest.clear();
                self.rest.extend(v.iter().zip(c).map(|(x, c)| x * n - c));
                rot.apply(&self.rest, &mut self.out, &mut self.tmp);
            }
        }
        let (mut l1, mut l2) = (0.0f64, 0.0f64);
        code.fill(0);
        for (i, &x) in self.out.iter().enumerate() {
            if x > 0.0 {
                code[i / 8] |= 1 << (i % 8);
            }
            l1 += f64::from(x.abs());
            l2 += f64::from(x) * f64::from(x);
        }
        let zero = Factors {
            inv_a_sqrt_d: 0.0,
            gamma: 0.0,
        };
        let d = rot.d as f64;
        let inv = l2 / l1;
        // |x|^2 (1 - a^2) / a^2 = D inv^2 - |x|^2
        let gamma = ((d * inv * inv - l2).max(0.0) / (d - 1.0)).sqrt();
        let f = Factors {
            inv_a_sqrt_d: inv as f32,
            gamma: gamma as f32,
        };
        if f.inv_a_sqrt_d.is_finite() && f.gamma.is_finite() {
            Ok(f)
        } else {
            code.fill(0);
            Ok(zero)
        }
    }
}

/// Bytes eines Blocks aus 32 Vektoren: Codes byteweise transponiert, dann 32 `inv_a_sqrt_d`, dann 32 `gamma`.
pub(crate) fn block_bytes(code_dim: usize) -> usize {
    (code_dim / 8 + 8) * BLOCK
}

/// Legt Vektor `i` (0..32) im Block ab.
pub(crate) fn put_row(block: &mut [u8], i: usize, code: &[u8], f: Factors) {
    for (b, &c) in code.iter().enumerate() {
        block[b * BLOCK + i] = c;
    }
    let at = code.len() * BLOCK + i * 4;
    block[at..at + 4].copy_from_slice(&f.inv_a_sqrt_d.to_le_bytes());
    let at = at + BLOCK * 4;
    block[at..at + 4].copy_from_slice(&f.gamma.to_le_bytes());
}

fn floats(b: &[u8]) -> [f32; BLOCK] {
    let mut out = [0.0; BLOCK];
    for (o, c) in out.iter_mut().zip(b.chunks_exact(4)) {
        *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    }
    out
}

/// Zerlegt einen Block in Codes, `inv_a_sqrt_d`, `gamma`.
#[inline]
pub(crate) fn split_block(block: &[u8]) -> (&[u8], [f32; BLOCK], [f32; BLOCK]) {
    let (codes, rest) = block.split_at(block.len() - 8 * BLOCK);
    let (a, b) = rest.split_at(4 * BLOCK);
    (codes, floats(a), floats(b))
}

/// Eine vorbereitete Anfrage: 4-Bit-Tabelle für die Vorauswahl, int8 für die Verfeinerung.
#[derive(Clone, Debug)]
pub struct RabitqQuery {
    pub(crate) q8: Query,
    pub(crate) lut: Vec<u8>,
    d: usize,
    step: f32,
    norm2: f32,
    /// `sum |q'_i - h v_i|` plus Rundungsreserve.
    err_l1: f32,
    /// `sum (q'_i - h v_i)^2`.
    err_l2_sq: f32,
    /// Anteil des Schwerpunkts, siehe [`BoundParams`].
    base: f32,
    half_beta: f32,
    frame_id: u32,
}

impl RabitqQuery {
    pub fn new(frame: &Frame, v: &[f32]) -> Result<RabitqQuery> {
        if !v.iter().all(|x| x.is_finite()) {
            return Err(StoreError::InvalidInput("Anfrage enthält NaN oder Unendlich"));
        }
        let (mut base, mut half_beta) = (0.0f64, 0.0f64);
        let r = match &frame.center {
            Some(c) if c.len() == v.len() => {
                let c2 = norm2(c);
                let cq: f64 = c.iter().zip(v).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
                let beta = cq / c2;
                (base, half_beta) = (cq + beta * (1.0 - c2) / 2.0, beta / 2.0);
                let rest: Vec<f32> = v
                    .iter()
                    .zip(c)
                    .map(|(q, c)| (f64::from(*q) - beta * f64::from(*c)) as f32)
                    .collect();
                frame.rot.rotate(&rest)?
            }
            _ => frame.rot.rotate(v)?,
        };
        let max = r.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let norm2 = r.iter().map(|x| x * x).sum::<f32>();
        if !(norm2.is_finite() && (base as f32).is_finite() && (half_beta as f32).is_finite()) {
            return Err(StoreError::InvalidInput("Anfrage ist zu groß"));
        }
        let step = max / 15.0;
        let level = |x: f32| -> i32 {
            if step > 0.0 {
                // Nächste ungerade Zahl in -15..=15.
                let u = ((x / step + 15.0) * 0.5).round().clamp(0.0, 15.0) as i32;
                2 * u - 15
            } else {
                1
            }
        };
        let v4: Vec<i32> = r.iter().map(|&x| level(x)).collect();
        let (mut l1, mut l2) = (0.0f64, 0.0f64);
        for (&x, &l) in r.iter().zip(&v4) {
            let e = f64::from(x) - f64::from(step) * f64::from(l);
            l1 += e.abs();
            l2 += e * e;
        }
        let d = r.len();
        // Reserve für die drei f32-Produkte in `estimate_block` (|S| <= 15 h D).
        let slack = 4.0 * f64::from(f32::EPSILON) * 15.0 * f64::from(step) * d as f64;
        // Je Codebyte 32 Einträge: 16 für das niedrige, 16 für das hohe Halbbyte.
        let mut lut = Vec::with_capacity(d * 4);
        for q in v4.chunks_exact(4) {
            for m in 0..16u32 {
                let s: i32 = q
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| if m >> i & 1 == 1 { x } else { -x })
                    .sum();
                lut.push(((s + 60) / 2) as u8);
            }
        }
        Ok(RabitqQuery {
            q8: Query::new(v),
            lut,
            d,
            step,
            norm2,
            err_l1: ((l1 + slack) * (1.0 + 1e-6)) as f32,
            err_l2_sq: l2 as f32,
            base: base as f32,
            half_beta: half_beta as f32,
            frame_id: frame.id,
        })
    }

    /// Harte Schranke des Fehlers, den die 4-Bit-Anfrage und die f32-Rechnung verursachen.
    pub fn numeric_error(&self, f: Factors) -> f32 {
        let r2 = self.d as f32 * f.inv_a_sqrt_d * f.inv_a_sqrt_d;
        f.inv_a_sqrt_d * self.err_l1 + 8.0 * f32::EPSILON * (self.base.abs() + self.half_beta.abs() * r2)
    }

    pub(crate) fn frame_id(&self) -> u32 {
        self.frame_id
    }

    pub(crate) fn code_dim(&self) -> usize {
        self.d
    }

    pub(crate) fn bound_params(&self, eps: f32) -> BoundParams {
        BoundParams {
            step: self.step,
            offset: 15.0 * self.d as f32,
            d: self.d as f32,
            d1: self.d as f32 - 1.0,
            q2: self.norm2,
            eps2: eps * eps,
            qe2: eps * eps * self.err_l2_sq,
            base: self.base,
            half_beta: self.half_beta,
        }
    }
}

/// Kodierte Vektoren im Heap: dasselbe Blockformat wie `vectors.rbq`, für Messungen und
/// Aufrufer ohne Datei.
#[derive(Clone, Debug)]
pub struct RabitqBlocks {
    frame_id: u32,
    d: usize,
    rows: usize,
    data: Vec<u8>,
}

impl RabitqBlocks {
    pub fn build<'a>(frame: &Frame, vectors: impl IntoIterator<Item = &'a [f32]>) -> Result<RabitqBlocks> {
        let d = frame.rot.d;
        let mut enc = Encoder::new(frame.clone());
        let mut code = vec![0u8; d / 8];
        let (mut rows, mut data) = (0usize, Vec::new());
        for v in vectors {
            if rows.is_multiple_of(BLOCK) {
                data.resize(data.len() + block_bytes(d), 0);
            }
            let f = enc.encode(v, &mut code)?;
            let at = data.len() - block_bytes(d);
            put_row(&mut data[at..], rows % BLOCK, &code, f);
            rows += 1;
        }
        Ok(RabitqBlocks {
            frame_id: frame.id,
            d,
            rows,
            data,
        })
    }

    pub fn len(&self) -> usize {
        self.rows
    }

    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    pub fn factors(&self, row: usize) -> Option<Factors> {
        let block = self.data.chunks_exact(block_bytes(self.d)).nth(row / BLOCK)?;
        let (_, inv, gam) = split_block(block);
        (row < self.rows).then(|| Factors {
            inv_a_sqrt_d: inv[row % BLOCK],
            gamma: gam[row % BLOCK],
        })
    }

    /// Schätzer und obere Schranke (mit `eps` Standardabweichungen) je Zeile.
    pub fn estimate(&self, q: &RabitqQuery, eps: f32, est: &mut Vec<f32>, upper: &mut Vec<f32>) -> Result<()> {
        if q.d != self.d || q.frame_id != self.frame_id {
            return Err(StoreError::InvalidInput("Anfrage gehört zu einem anderen Bezugssystem"));
        }
        est.clear();
        upper.clear();
        let p = q.bound_params(eps);
        let (mut acc, mut e, mut u) = ([0u16; BLOCK], [0f32; BLOCK], [0f32; BLOCK]);
        for block in self.data.chunks_exact(block_bytes(self.d)) {
            let (codes, inv, gam) = split_block(block);
            kernels::scan_block(codes, &q.lut, &mut acc);
            kernels::estimate_block(&p, &inv, &gam, &acc, &mut e);
            kernels::bounds_block(&p, &inv, &gam, &acc, &mut u);
            est.extend_from_slice(&e);
            upper.extend_from_slice(&u);
        }
        est.truncate(self.rows);
        upper.truncate(self.rows);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vecs(seed: u64, n: usize, dim: usize) -> Vec<Vec<f32>> {
        let mut r = SplitMix(seed);
        (0..n).map(|_| (0..dim).map(|_| r.gauss() as f32).collect()).collect()
    }

    fn dot(a: &[f32], b: &[f32]) -> f64 {
        a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum()
    }

    #[test]
    fn footprint_matches_the_claimed_numbers() {
        let mb = |dim| 100_000 * bytes_per_vector(dim);
        assert_eq!(mb(384), 5_600_000);
        assert_eq!(mb(768), 10_400_000);
        assert_eq!(mb(1024), 13_600_000);
    }

    #[test]
    fn rotations_preserve_dot_products() {
        for dim in [100u32, 128, 384, 1024] {
            let v = vecs(1, 2, dim as usize);
            let want = dot(&v[0], &v[1]);
            for rot in [
                Rotation::standard(dim).unwrap(),
                Rotation::hadamard(dim, 1, 5).unwrap(),
                Rotation::identity(dim).unwrap(),
                Rotation::dense(dim.min(384), 5).unwrap(),
            ] {
                if rot.dim != dim as usize {
                    continue;
                }
                let got = dot(&rot.rotate(&v[0]).unwrap(), &rot.rotate(&v[1]).unwrap());
                assert!((got - want).abs() < 1e-2, "dim {dim}: {got} statt {want}");
            }
        }
    }

    #[test]
    fn one_round_stays_in_its_block_three_rounds_reach_everything() {
        let mut v = vec![0.0f32; 384];
        v[5] = 1.0;
        let touched = |rounds| {
            let r = Rotation::hadamard(384, rounds, 9).unwrap().rotate(&v).unwrap();
            r.iter().filter(|x| x.abs() > 1e-9).count()
        };
        assert_eq!(touched(1), 128);
        assert!(touched(3) > 300);
    }

    /// Der harte Teil: gegen den Schätzer mit ungerundeter Anfrage, in f64 nachgerechnet.
    #[test]
    fn numeric_error_is_a_hard_bound() {
        for dim in [100usize, 384, 1024] {
            let rot = Rotation::standard(dim as u32).unwrap();
            let frame = Frame::plain(rot.clone());
            let data = vecs(3, 200, dim);
            let set = RabitqBlocks::build(&frame, data.iter().map(Vec::as_slice)).unwrap();
            let (mut est, mut ub) = (Vec::new(), Vec::new());
            for q in vecs(4, 20, dim) {
                let rq = RabitqQuery::new(&frame, &q).unwrap();
                set.estimate(&rq, 3.0, &mut est, &mut ub).unwrap();
                let qr = rot.rotate(&q).unwrap();
                for (i, x) in data.iter().enumerate() {
                    let xr = rot.rotate(x).unwrap();
                    let s: f64 = xr
                        .iter()
                        .zip(&qr)
                        .map(|(a, b)| if *a > 0.0 { f64::from(*b) } else { -f64::from(*b) })
                        .sum();
                    let f = set.factors(i).unwrap();
                    let ideal = f64::from(f.inv_a_sqrt_d) * s;
                    assert!((ideal - f64::from(est[i])).abs() <= f64::from(rq.numeric_error(f)));
                }
            }
        }
    }

    #[test]
    fn norm_is_recoverable_from_the_eight_bytes() {
        let rot = Rotation::standard(384).unwrap();
        let mut enc = Encoder::new(Frame::plain(rot));
        let mut code = [0u8; 48];
        for (i, mut v) in vecs(8, 20, 384).into_iter().enumerate() {
            v.iter_mut().for_each(|x| *x *= 0.01 * (i + 1) as f32);
            let f = enc.encode(&v, &mut code).unwrap();
            let got = 384.0 * f.inv_a_sqrt_d.powi(2) - 383.0 * f.gamma.powi(2);
            let want = dot(&v, &v) as f32;
            assert!((got - want).abs() / want < 1e-4, "{got} statt {want}");
        }
    }

    #[test]
    fn degenerate_inputs_do_not_panic() {
        let frame = Frame::plain(Rotation::standard(384).unwrap());
        let mut one = vec![0.0f32; 384];
        one[0] = 1.0;
        let data = [vec![0.0f32; 384], vec![f32::NAN; 384], vec![f32::MAX; 384], one.clone()];
        let set = RabitqBlocks::build(&frame, data.iter().map(Vec::as_slice)).unwrap();
        let (mut est, mut ub) = (Vec::new(), Vec::new());
        set.estimate(&RabitqQuery::new(&frame, &one).unwrap(), 3.0, &mut est, &mut ub)
            .unwrap();
        assert_eq!((est[0], est[1], est[2]), (0.0, 0.0, 0.0));
        assert!(est.iter().chain(&ub).all(|x| x.is_finite()));
        set.estimate(&RabitqQuery::new(&frame, &[0.0; 384]).unwrap(), 3.0, &mut est, &mut ub)
            .unwrap();
        assert!(est.iter().chain(&ub).all(|x| x.is_finite()));
        assert!(RabitqQuery::new(&frame, &[f32::NAN; 384]).is_err());
        assert!(RabitqQuery::new(&frame, &[f32::MAX; 384]).is_err());
        assert!(RabitqQuery::new(&frame, &one[..10]).is_err());
        assert!(Rotation::standard(1).is_err() && Rotation::standard(4097).is_err());
    }

    /// Der Schwerpunkt darf nur die Streuung ändern, nicht den Erwartungswert, und die
    /// harte Schranke muss auch mit ihm halten.
    #[test]
    fn centering_is_exact_apart_from_the_estimated_part() {
        let dim = 384;
        let offset = &vecs(21, 1, dim)[0];
        let mut data = vecs(22, 300, dim);
        for v in &mut data {
            v.iter_mut().zip(offset).for_each(|(x, o)| *x = 0.5 * *x + *o);
            let n = norm2(v).sqrt() as f32;
            v.iter_mut().for_each(|x| *x /= n);
        }
        let mean: Vec<f32> = (0..dim)
            .map(|j| data.iter().map(|v| v[j]).sum::<f32>() / 300.0)
            .collect();
        let rot = Rotation::standard(384).unwrap();
        let plain = Frame::plain(rot.clone());
        let centered = Frame::centered(rot.clone(), &mean).unwrap();
        let q: Vec<f32> = data[0].iter().map(|x| 3.0 * x).collect(); // Länge der Anfrage ist frei
        let spread = |frame: &Frame| {
            let set = RabitqBlocks::build(frame, data.iter().map(Vec::as_slice)).unwrap();
            let (mut est, mut ub) = (Vec::new(), Vec::new());
            set.estimate(&RabitqQuery::new(frame, &q).unwrap(), 3.0, &mut est, &mut ub)
                .unwrap();
            let e: Vec<f64> = data.iter().zip(&est).map(|(x, &e)| f64::from(e) - dot(x, &q)).collect();
            let m = e.iter().sum::<f64>() / 300.0;
            ((e.iter().map(|x| (x - m).powi(2)).sum::<f64>() / 300.0).sqrt(), m.abs())
        };
        let ((wide, _), (narrow, bias)) = (spread(&plain), spread(&centered));
        assert!(narrow < 0.6 * wide, "{narrow} gegen {wide}");
        assert!(bias < 0.3 * narrow, "Verzerrung {bias} bei Streuung {narrow}");

        let set = RabitqBlocks::build(&centered, data.iter().map(Vec::as_slice)).unwrap();
        let rq = RabitqQuery::new(&centered, &q).unwrap();
        let (mut est, mut ub) = (Vec::new(), Vec::new());
        set.estimate(&rq, 3.0, &mut est, &mut ub).unwrap();
        let (c2, cq) = (norm2(&mean), dot(&mean, &q));
        let beta = cq / c2;
        let rest: Vec<f32> = q
            .iter()
            .zip(&mean)
            .map(|(q, c)| (f64::from(*q) - beta * f64::from(*c)) as f32)
            .collect();
        let qr = rot.rotate(&rest).unwrap();
        for (i, x) in data.iter().enumerate() {
            let r: Vec<f32> = x.iter().zip(&mean).map(|(x, c)| x - c).collect();
            let s: f64 = rot
                .rotate(&r)
                .unwrap()
                .iter()
                .zip(&qr)
                .map(|(a, b)| if *a > 0.0 { f64::from(*b) } else { -f64::from(*b) })
                .sum();
            let f = set.factors(i).unwrap();
            let ideal = f64::from(f.inv_a_sqrt_d) * s + beta * dot(&r, &mean) + cq;
            assert!(
                (ideal - f64::from(est[i])).abs() <= f64::from(rq.numeric_error(f)),
                "Zeile {i}"
            );
        }
        assert!(set
            .estimate(&RabitqQuery::new(&plain, &q).unwrap(), 3.0, &mut est, &mut ub)
            .is_err());
        assert!(RabitqQuery::new(&centered, &q[..5]).is_err());
    }
}
