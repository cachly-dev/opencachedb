//! Zwei-Stufen-Vektorsuche ohne Heap-Allokation im Suchpfad.
//!
//! # Layout (alles zeilenweise, flach, ohne Zeiger)
//!
//! | Slice | Typ | Laenge | Inhalt |
//! |---|---|---|---|
//! | `mean` | `f32` | `dim` | Mittelwert je Dimension (Schwelle der 1-Bit-Codes) |
//! | `bits` | `u64` | `n * words`, `words = ceil(dim/64)` | Bit `j` = `x[j] > mean[j]`, Restbits 0 |
//! | `codes` | `i8` | `n * dim` | `round(x[j] / scale)`, symmetrisch in `[-127, 127]` |
//! | `scales` | `f32` | `n` | `max_j |x[j]| / 127` je Vektor |
//!
//! Diese vier Slices sind alles, was die Suche liest ([`VectorView`]); sie
//! koennen aus einem eigenen Puffer oder einem mmap von cortex-store kommen.
//!
//! # Ablauf
//!
//! 1. **Prefilter**: Anfrage -> 1-Bit-Code, XOR + POPCNT gegen den ganzen
//!    `bits`-Slab ([`Simd::hamming_scan`]) in einen vorab angelegten
//!    `u16`-Puffer. Die `C` kleinsten Abstaende werden per Histogramm
//!    (Zaehlsortierung ueber `0..=dim`) ausgewaehlt: zwei lineare Laeufe, kein Heap.
//! 2. **Rescore**: asymmetrisch. Die Anfrage bleibt fein (Gewichtszeile `i16`,
//!    `|w| <= 8191`, das ist die Query-LUT: `dim * 2` Byte, bei 384 Dimensionen
//!    768 Byte, liegt also in L1), die Datenbank grob (`i8`). Score =
//!    `scale_i * qscale * sum w[j] * code_i[j]` (AVX2 `madd`, exakt in `i32`).
//!
//! Eine Tabelle mit 256 Eintraegen je Dimension (`dim * 256 * 4` Byte) waere
//! bei linearer Quantisierung mathematisch dasselbe Produkt, braucht aber
//! Gather-Zugriffe und passt bei 384 Dimensionen nicht in 64 KiB; deshalb ist
//! die LUT hier zur Gewichtszeile zusammengefaltet.

use crate::simd::{Simd, MAX_DOT_LEN, Q_MAX};
use crate::topk::{sort_hits, TopK};

pub use crate::topk::Hit as VecHit;

/// Kodierte Vektoren mit eigenem Speicher. Fuer die Suche: [`Self::view`].
pub struct VectorSet {
    dim: usize,
    mean: Vec<f32>,
    bits: Vec<u64>,
    codes: Vec<i8>,
    scales: Vec<f32>,
}

impl VectorSet {
    /// Kodiert `data` (zeilenweise, `n * dim` Werte).
    pub fn build(dim: usize, data: &[f32]) -> Self {
        assert!(dim > 0 && dim <= MAX_DOT_LEN, "dim muss in 1..={MAX_DOT_LEN} liegen");
        assert_eq!(data.len() % dim, 0, "data.len() ist kein Vielfaches von dim");
        let n = data.len() / dim;
        let words = dim.div_ceil(64);
        let mut acc = vec![0.0f64; dim];
        for row in data.chunks_exact(dim) {
            for (a, &x) in acc.iter_mut().zip(row) {
                *a += x as f64;
            }
        }
        let mean: Vec<f32> = acc.iter().map(|a| (a / n.max(1) as f64) as f32).collect();
        let mut bits = vec![0u64; n * words];
        let mut codes = vec![0i8; n * dim];
        let mut scales = vec![0f32; n];
        for (i, row) in data.chunks_exact(dim).enumerate() {
            encode_bits(row, &mean, &mut bits[i * words..(i + 1) * words]);
            let amax = row.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            scales[i] = scale;
            for (c, &x) in codes[i * dim..(i + 1) * dim].iter_mut().zip(row) {
                *c = (x / scale).round().clamp(-127.0, 127.0) as i8;
            }
        }
        VectorSet {
            dim,
            mean,
            bits,
            codes,
            scales,
        }
    }

    pub fn view(&self) -> VectorView<'_> {
        VectorView::new(self.dim, &self.mean, &self.bits, &self.codes, &self.scales)
            .expect("eigenes Layout ist gueltig")
    }

    pub fn len(&self) -> usize {
        self.scales.len()
    }

    pub fn is_empty(&self) -> bool {
        self.scales.is_empty()
    }

    /// Byte fuer beide Stufen (ohne `mean`).
    pub fn bytes(&self) -> usize {
        self.bits.len() * 8 + self.codes.len() + self.scales.len() * 4
    }
}

fn encode_bits(row: &[f32], mean: &[f32], out: &mut [u64]) {
    out.fill(0);
    for (j, (&x, &m)) in row.iter().zip(mean).enumerate() {
        if x > m {
            out[j / 64] |= 1 << (j % 64);
        }
    }
}

/// Geliehene Sicht auf kodierte Vektoren (siehe Modul-Doku fuer das Layout).
#[derive(Clone, Copy)]
pub struct VectorView<'a> {
    dim: usize,
    words: usize,
    mean: &'a [f32],
    bits: &'a [u64],
    codes: &'a [i8],
    scales: &'a [f32],
}

impl<'a> VectorView<'a> {
    /// Prueft die Laengen gegen das Layout.
    pub fn new(
        dim: usize,
        mean: &'a [f32],
        bits: &'a [u64],
        codes: &'a [i8],
        scales: &'a [f32],
    ) -> Result<Self, &'static str> {
        if dim == 0 || dim > MAX_DOT_LEN {
            return Err("dim ausserhalb 1..=2048");
        }
        let words = dim.div_ceil(64);
        let n = scales.len();
        if mean.len() != dim {
            return Err("mean.len() != dim");
        }
        if bits.len() != n * words {
            return Err("bits.len() != n * ceil(dim/64)");
        }
        if codes.len() != n * dim {
            return Err("codes.len() != n * dim");
        }
        Ok(VectorView {
            dim,
            words,
            mean,
            bits,
            codes,
            scales,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn len(&self) -> usize {
        self.scales.len()
    }

    pub fn is_empty(&self) -> bool {
        self.scales.is_empty()
    }
}

/// Wiederverwendbarer Sucher; alle Puffer werden in [`Self::new`] angelegt.
pub struct TwoStageSearcher {
    simd: Simd,
    dim: usize,
    candidates: usize,
    dist: Vec<u16>,
    hist: Vec<u32>,
    cand: Vec<u32>,
    qbits: Vec<u64>,
    qw: Vec<i16>,
    top: TopK,
}

impl TwoStageSearcher {
    /// Sucher fuer `view` mit `candidates` Kandidaten aus Stufe 1 und den
    /// besten Kernen dieser CPU.
    pub fn new(view: &VectorView, candidates: usize) -> Self {
        Self::with_simd(view, candidates, Simd::detect())
    }

    pub fn with_simd(view: &VectorView, candidates: usize, simd: Simd) -> Self {
        let candidates = candidates.max(1);
        TwoStageSearcher {
            simd,
            dim: view.dim,
            candidates,
            dist: vec![0; view.len()],
            hist: vec![0; view.dim + 1],
            cand: Vec::with_capacity(candidates.min(view.len())),
            qbits: vec![0; view.words],
            qw: vec![0; view.dim],
            top: TopK::default(),
        }
    }

    pub fn simd(&self) -> Simd {
        self.simd
    }

    /// Kandidaten der letzten Anfrage (Zeilennummern, aufsteigend).
    pub fn last_candidates(&self) -> &[u32] {
        &self.cand
    }

    /// Top-`k` (genaeherter Kosinus bzw. Skalarprodukt). `out` wird geleert und
    /// sortiert gefuellt. Alloziert nicht, solange `view.len()` nicht waechst
    /// und `k` nicht groesser ist als bei einem frueheren Aufruf.
    pub fn search(&mut self, view: &VectorView, query: &[f32], k: usize, out: &mut Vec<VecHit>) {
        assert_eq!(view.dim, self.dim, "Sucher fuer andere Dimension angelegt");
        assert_eq!(query.len(), self.dim);
        out.clear();
        let n = view.len();
        if k == 0 || n == 0 {
            return;
        }
        if self.dist.len() < n {
            self.dist.resize(n, 0);
        }
        // Stufe 1: 1-Bit-Prefilter.
        encode_bits(query, view.mean, &mut self.qbits);
        let dist = &mut self.dist[..n];
        self.simd.hamming_scan(&self.qbits, view.bits, dist);
        self.hist.fill(0);
        for &d in dist.iter() {
            self.hist[d as usize] += 1;
        }
        let c = self.candidates.min(n);
        let mut cum = 0u32;
        let mut cut = 0usize;
        for (t, &h) in self.hist.iter().enumerate() {
            if cum + h >= c as u32 {
                cut = t;
                break;
            }
            cum += h;
        }
        let mut at_cut = c as u32 - cum;
        self.cand.clear();
        for (i, &d) in dist.iter().enumerate() {
            let d = d as usize;
            if d < cut {
                self.cand.push(i as u32);
            } else if d == cut && at_cut > 0 {
                self.cand.push(i as u32);
                at_cut -= 1;
            }
        }
        // Stufe 2: asymmetrisches int8-Rescore.
        let qmax = query.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let qscale = if qmax > 0.0 { qmax / Q_MAX as f32 } else { 1.0 };
        for (w, &x) in self.qw.iter_mut().zip(query) {
            *w = (x / qscale).round().clamp(-(Q_MAX as f32), Q_MAX as f32) as i16;
        }
        self.top.reset(k);
        let dim = self.dim;
        for &i in &self.cand {
            let i = i as usize;
            let dot = self.simd.dot_i16_i8(&self.qw, &view.codes[i * dim..(i + 1) * dim]);
            let score = dot as f32 * view.scales[i] * qscale;
            self.top.push(VecHit { doc: i as u32, score });
        }
        self.top.sorted_into(out);
    }
}

/// Exakte Float32-Brute-Force (Skalarprodukt), Massstab fuer Recall@k.
pub fn exact_topk(dim: usize, data: &[f32], query: &[f32], k: usize, out: &mut Vec<VecHit>) {
    out.clear();
    out.extend(data.chunks_exact(dim).enumerate().map(|(i, row)| VecHit {
        doc: i as u32,
        score: row.iter().zip(query).map(|(a, b)| a * b).sum(),
    }));
    sort_hits(out);
    out.truncate(k);
}

/// Anteil von `truth`, der in `got` vorkommt (Recall@`truth.len()`).
pub fn recall(got: &[VecHit], truth: &[VecHit]) -> f64 {
    if truth.is_empty() {
        return 1.0;
    }
    let hit = truth.iter().filter(|t| got.iter().any(|g| g.doc == t.doc)).count();
    hit as f64 / truth.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth;

    #[test]
    fn view_rejects_bad_layout() {
        let m = [0.0f32; 64];
        assert!(VectorView::new(64, &m, &[0; 2], &[0; 128], &[1.0; 2]).is_ok());
        assert!(VectorView::new(64, &m, &[0; 3], &[0; 128], &[1.0; 2]).is_err());
        assert!(VectorView::new(64, &m, &[0; 2], &[0; 127], &[1.0; 2]).is_err());
        assert!(VectorView::new(64, &m[..10], &[0; 2], &[0; 128], &[1.0; 2]).is_err());
        assert!(VectorView::new(0, &[], &[], &[], &[]).is_err());
    }

    #[test]
    fn all_candidates_means_int8_ranking() {
        // Mit C = n ist Stufe 1 wirkungslos: das Ergebnis ist das reine int8-Ranking.
        // Je Cluster liegen ~100 Vektoren dicht beieinander; der Quantisierungsfehler
        // vertauscht dort gelegentlich Platz 10 und 11 (gemessen 0,96).
        let dim = 64;
        let data = synth::clustered_vectors(1, 2000, dim, 20, 0.3);
        let qs = synth::perturbed_queries(2, &data, dim, 50, 0.05);
        let set = VectorSet::build(dim, &data);
        let view = set.view();
        let mut s = TwoStageSearcher::new(&view, 2000);
        let (mut got, mut truth) = (Vec::new(), Vec::new());
        let mut r = 0.0;
        for q in qs.chunks_exact(dim) {
            s.search(&view, q, 10, &mut got);
            assert_eq!(s.last_candidates().len(), 2000);
            exact_topk(dim, &data, q, 10, &mut truth);
            r += recall(&got, &truth);
        }
        assert!(r / 50.0 >= 0.93, "recall {}", r / 50.0);
    }

    #[test]
    fn kernels_give_identical_results() {
        let dim = 100; // nicht durch 16 und nicht durch 64 teilbar
        let data = synth::clustered_vectors(3, 3000, dim, 30, 0.4);
        let qs = synth::perturbed_queries(4, &data, dim, 20, 0.1);
        let set = VectorSet::build(dim, &data);
        let view = set.view();
        let mut want = Vec::new();
        let mut got = Vec::new();
        let mut base = TwoStageSearcher::with_simd(&view, 200, Simd::portable());
        for simd in Simd::available() {
            let mut s = TwoStageSearcher::with_simd(&view, 200, simd);
            for q in qs.chunks_exact(dim) {
                base.search(&view, q, 10, &mut want);
                s.search(&view, q, 10, &mut got);
                assert_eq!(got, want, "{:?}", simd.level());
            }
        }
    }

    #[test]
    fn small_and_degenerate() {
        let dim = 8;
        let data = vec![0.0f32; dim * 3];
        let set = VectorSet::build(dim, &data);
        let view = set.view();
        let mut s = TwoStageSearcher::new(&view, 10);
        let mut out = Vec::new();
        s.search(&view, &[0.0; 8], 5, &mut out);
        assert_eq!(out.len(), 3);
        s.search(&view, &[1.0; 8], 0, &mut out);
        assert!(out.is_empty());
        let empty = VectorSet::build(dim, &[]);
        let ev = empty.view();
        let mut s = TwoStageSearcher::new(&ev, 10);
        s.search(&ev, &[1.0; 8], 5, &mut out);
        assert!(out.is_empty());
    }
}
