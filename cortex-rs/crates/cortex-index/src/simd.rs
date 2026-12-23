//! Rechenkerne mit Laufzeit-Erkennung.
//!
//! [`Simd`] kann nur ueber [`Simd::detect`], [`Simd::portable`] oder
//! [`Simd::with_level`] entstehen; alle drei pruefen die CPU. Dadurch ist jeder
//! Aufruf eines `#[target_feature]`-Kerns durch eine vorherige Erkennung
//! gedeckt (siehe SAFETY-Kommentare). Auf Nicht-x86-CPUs gibt es nur den
//! portablen Pfad; `u64::count_ones` und die Ganzzahl-Schleifen werden dort vom
//! Compiler selbst vektorisiert (z. B. NEON `cnt` auf aarch64).
//!
//! Alle Kerne liefern auf jeder Stufe exakt dasselbe Ergebnis (Ganzzahlen).

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Ausbaustufe der Kerne.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    /// Reines Rust, jede CPU.
    Portable,
    /// x86-64 mit `popcnt`.
    Popcnt,
    /// x86-64 mit `avx2` und `popcnt`.
    Avx2,
}

/// Groesster Betrag eines Anfrage-Gewichts fuer [`Simd::dot_i16_i8`].
pub const Q_MAX: i16 = 8191;
/// Groesste Laenge fuer [`Simd::dot_i16_i8`]: `Q_MAX * 128 * MAX_DOT_LEN < 2^31`.
pub const MAX_DOT_LEN: usize = 2048;

/// Ausgewaehlte Kerne (Kopie ist billig).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Simd {
    level: Level,
}

fn supported(level: Level) -> bool {
    match level {
        Level::Portable => true,
        #[cfg(target_arch = "x86_64")]
        Level::Popcnt => is_x86_feature_detected!("popcnt"),
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 => is_x86_feature_detected!("popcnt") && is_x86_feature_detected!("avx2"),
        #[cfg(not(target_arch = "x86_64"))]
        _ => false,
    }
}

impl Simd {
    /// Beste Stufe, die diese CPU kann.
    pub fn detect() -> Self {
        let level = [Level::Avx2, Level::Popcnt]
            .into_iter()
            .find(|&l| supported(l))
            .unwrap_or(Level::Portable);
        Simd { level }
    }

    pub fn portable() -> Self {
        Simd { level: Level::Portable }
    }

    /// Genau diese Stufe, falls die CPU sie kann.
    pub fn with_level(level: Level) -> Option<Self> {
        supported(level).then_some(Simd { level })
    }

    /// Alle Stufen, die diese CPU kann (fuer Gleichheitstests).
    pub fn available() -> Vec<Simd> {
        [Level::Portable, Level::Popcnt, Level::Avx2]
            .into_iter()
            .filter_map(Simd::with_level)
            .collect()
    }

    pub fn level(&self) -> Level {
        self.level
    }

    /// Hamming-Abstand zweier gleich langer Bitvektoren.
    #[inline]
    pub fn hamming(&self, a: &[u64], b: &[u64]) -> u32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum()
    }

    /// `out[i] = hamming(query, slab[i*w..(i+1)*w])` mit `w = query.len()`.
    /// Ein Durchlauf ueber den flachen Slab, ohne Allokation.
    pub fn hamming_scan(&self, query: &[u64], slab: &[u64], out: &mut [u16]) {
        assert!(!query.is_empty() && query.len() * 64 <= u16::MAX as usize);
        assert_eq!(slab.len(), out.len() * query.len());
        match self.level {
            #[cfg(target_arch = "x86_64")]
            Level::Popcnt | Level::Avx2 => {
                // SAFETY: `self.level` ist nur gesetzt, wenn `supported` popcnt erkannt hat.
                unsafe { hamming_scan_popcnt(query, slab, out) }
            }
            _ => hamming_scan_body(query, slab, out),
        }
    }

    /// Skalarprodukt `sum q[i] * x[i]` (exakt, `i32`). Verlangt
    /// `|q[i]| <= Q_MAX` und `len <= MAX_DOT_LEN`; dann gibt es keinen Ueberlauf.
    #[inline]
    pub fn dot_i16_i8(&self, q: &[i16], x: &[i8]) -> i32 {
        assert_eq!(q.len(), x.len());
        debug_assert!(q.len() <= MAX_DOT_LEN);
        match self.level {
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => {
                // SAFETY: `Level::Avx2` ist nur gesetzt, wenn `supported` avx2 erkannt hat;
                // die Laengen sind oben geprueft.
                unsafe { dot_i16_i8_avx2(q, x) }
            }
            _ => dot_i16_i8_portable(q, x),
        }
    }
}

#[inline(always)]
fn hamming_scan_body(query: &[u64], slab: &[u64], out: &mut [u16]) {
    let w = query.len();
    if w == 6 {
        // Haeufigster Fall (384 Dimensionen): fest ausgerollt.
        let q: &[u64; 6] = query.try_into().expect("w == 6");
        for (o, v) in out.iter_mut().zip(slab.chunks_exact(6)) {
            let v: &[u64; 6] = v.try_into().expect("chunks_exact(6)");
            *o = q.iter().zip(v).map(|(a, b)| (a ^ b).count_ones()).sum::<u32>() as u16;
        }
        return;
    }
    for (o, v) in out.iter_mut().zip(slab.chunks_exact(w)) {
        *o = query.iter().zip(v).map(|(a, b)| (a ^ b).count_ones()).sum::<u32>() as u16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn hamming_scan_popcnt(query: &[u64], slab: &[u64], out: &mut [u16]) {
    // Derselbe Rumpf, hier mit `popcnt` uebersetzt.
    hamming_scan_body(query, slab, out)
}

#[inline]
fn dot_i16_i8_portable(q: &[i16], x: &[i8]) -> i32 {
    q.iter().zip(x).map(|(&a, &b)| a as i32 * b as i32).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i16_i8_avx2(q: &[i16], x: &[i8]) -> i32 {
    let n = q.len();
    let chunks = n / 16;
    let mut acc = _mm256_setzero_si256();
    for i in 0..chunks {
        // SAFETY: i*16 + 16 <= n fuer beide Slices (gleiche Laenge, geprueft vom Aufrufer);
        // `loadu` verlangt keine Ausrichtung.
        unsafe {
            let xv = _mm_loadu_si128(x.as_ptr().add(i * 16) as *const __m128i);
            let qv = _mm256_loadu_si256(q.as_ptr().add(i * 16) as *const __m256i);
            // i8 -> i16 vorzeichenrichtig, dann Paarprodukte als i32 aufsummiert.
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(xv), qv));
        }
    }
    let lo = _mm256_castsi256_si128(acc);
    let hi = _mm256_extracti128_si256::<1>(acc);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
    let mut total = _mm_cvtsi128_si32(s);
    total += dot_i16_i8_portable(&q[chunks * 16..], &x[chunks * 16..]);
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::Rng;

    #[test]
    fn all_levels_agree() {
        let mut rng = Rng::new(11);
        for len in [0usize, 1, 15, 16, 17, 64, 384, 385, MAX_DOT_LEN] {
            let q: Vec<i16> = (0..len)
                .map(|_| (rng.below(2 * Q_MAX as u64 + 1) as i32 - Q_MAX as i32) as i16)
                .collect();
            let x: Vec<i8> = (0..len).map(|_| rng.next_u64() as i8).collect();
            let want = dot_i16_i8_portable(&q, &x);
            for s in Simd::available() {
                assert_eq!(s.dot_i16_i8(&q, &x), want, "{:?} len={len}", s.level());
            }
        }
        // Extremfall ohne Ueberlauf.
        let q = vec![Q_MAX; MAX_DOT_LEN];
        let x = vec![-128i8; MAX_DOT_LEN];
        for s in Simd::available() {
            assert_eq!(s.dot_i16_i8(&q, &x), -(Q_MAX as i32) * 128 * MAX_DOT_LEN as i32);
        }
        for w in [1usize, 2, 6, 7, 12] {
            let n = 50;
            let query: Vec<u64> = (0..w).map(|_| rng.next_u64()).collect();
            let slab: Vec<u64> = (0..w * n).map(|_| rng.next_u64()).collect();
            let want: Vec<u16> = slab
                .chunks(w)
                .map(|v| Simd::portable().hamming(&query, v) as u16)
                .collect();
            for s in Simd::available() {
                let mut out = vec![0u16; n];
                s.hamming_scan(&query, &slab, &mut out);
                assert_eq!(out, want, "{:?} w={w}", s.level());
            }
        }
    }

    #[test]
    fn detect_is_available() {
        let d = Simd::detect();
        assert!(Simd::available().contains(&d));
        assert!(Simd::with_level(Level::Portable).is_some());
    }
}
