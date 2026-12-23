//! Rechenkerne mit Laufzeitwahl (AVX2 oder portabel). Beide Wege liefern bitgleiche Ergebnisse.
//!
//! `unsafe` steht hier nur für den Aufruf der AVX2-Fassungen nach geprüfter
//! CPU-Erkennung und für das Laden/Speichern von 32-Byte-Stücken.

use crate::quant;

/// Vektoren je Block; ein AVX2-Register fasst genau ein Codebyte aller 32.
pub(crate) const BLOCK: usize = 32;

fn avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Welcher Weg auf dieser CPU läuft (für Berichte).
pub fn kernel_name() -> &'static str {
    if avx2() {
        "avx2"
    } else {
        "portabel"
    }
}

/// Bewertet einen transponierten Block: `codes[b * 32 + v]` ist Codebyte `b` von
/// Vektor `v`, `lut[b * 32 ..]` enthält 16 Werte für das niedrige und 16 für das
/// hohe Halbbyte (jeder höchstens 60). `acc[v]` = Summe der Tabellenwerte.
///
/// Überlauf: höchstens 15 je Dimension, also bis 4096 Dimensionen sicher in `u16`.
#[inline]
pub(crate) fn scan_block(codes: &[u8], lut: &[u8], acc: &mut [u16; BLOCK]) {
    debug_assert_eq!(codes.len(), lut.len());
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: AVX2 ist eben erkannt; weitere Vorbedingungen hat die Funktion nicht.
        #[allow(unsafe_code)]
        unsafe {
            scan_block_avx2(codes, lut, acc)
        };
        return;
    }
    scan_block_portable(codes, lut, acc);
}

fn scan_block_portable(codes: &[u8], lut: &[u8], acc: &mut [u16; BLOCK]) {
    acc.fill(0);
    for (c, l) in codes.chunks_exact(32).zip(lut.chunks_exact(32)) {
        let (lo, hi) = l.split_at(16);
        for (a, &x) in acc.iter_mut().zip(c) {
            *a += u16::from(lo[usize::from(x & 15)]) + u16::from(hi[usize::from(x >> 4)]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn scan_block_avx2(codes: &[u8], lut: &[u8], acc: &mut [u16; BLOCK]) {
    use std::arch::x86_64::*;
    let low4 = _mm256_set1_epi8(15);
    let low8 = _mm256_set1_epi16(0xff);
    let mut even = _mm256_setzero_si256();
    let mut odd = _mm256_setzero_si256();
    // Zwei Codebytes je Schritt: ihre Summe (höchstens 240) passt noch in ein Byte. Die Zahl
    // der Codebytes ist ein Vielfaches von 16 (`code_dim`), es bleibt also kein Rest.
    for (c, l) in codes.chunks_exact(64).zip(lut.chunks_exact(64)) {
        let half = |c: &[u8], l: &[u8]| {
            debug_assert!(c.len() == 32 && l.len() == 32);
            // SAFETY: `c` und `l` sind Hälften eines 64-Byte-Stücks, also je 32 lesbare Bytes;
            // gelesen werden c[0..32], l[0..16], l[16..32]. `loadu` verlangt keine Ausrichtung.
            let (x, lo, hi) = unsafe {
                (
                    _mm256_loadu_si256(c.as_ptr().cast()),
                    _mm256_broadcastsi128_si256(_mm_loadu_si128(l.as_ptr().cast())),
                    _mm256_broadcastsi128_si256(_mm_loadu_si128(l[16..].as_ptr().cast())),
                )
            };
            _mm256_add_epi8(
                _mm256_shuffle_epi8(lo, _mm256_and_si256(x, low4)),
                _mm256_shuffle_epi8(hi, _mm256_and_si256(_mm256_srli_epi16::<4>(x), low4)),
            )
        };
        let s = _mm256_add_epi8(half(&c[..32], &l[..32]), half(&c[32..], &l[32..]));
        even = _mm256_add_epi16(even, _mm256_and_si256(s, low8));
        odd = _mm256_add_epi16(odd, _mm256_srli_epi16::<8>(s));
    }
    let a = _mm256_unpacklo_epi16(even, odd);
    let b = _mm256_unpackhi_epi16(even, odd);
    let first = _mm256_permute2x128_si256::<0x20>(a, b);
    let second = _mm256_permute2x128_si256::<0x31>(a, b);
    let (p, q) = acc.split_at_mut(16);
    // SAFETY: `p` und `q` sind je 16 u16 = 32 Bytes lang und beschreibbar.
    unsafe {
        _mm256_storeu_si256(p.as_mut_ptr().cast(), first);
        _mm256_storeu_si256(q.as_mut_ptr().cast(), second);
    }
}

/// Holt eine Zeile vorab in den Cache. Nur ein Hinweis an die CPU, ohne Wirkung auf Ergebnisse.
#[inline]
pub(crate) fn prefetch(row: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    for line in row.chunks(64) {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        // SAFETY: `prefetch` greift nicht zu und kann nicht fehlschlagen; der Zeiger ist gültig.
        #[allow(unsafe_code)]
        unsafe {
            _mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast())
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = row;
}

/// Skalarprodukt zweier int8-Zeilen, bitgleich zu [`quant::dot_i8`].
#[inline]
pub(crate) fn dot_i8(row: &[u8], query: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: AVX2 ist eben erkannt; der Rumpf ist sicherer Code.
        #[allow(unsafe_code)]
        return unsafe { dot_i8_avx2(row, query) };
    }
    quant::dot_i8(row, query)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn dot_i8_avx2(row: &[u8], query: &[i8]) -> i32 {
    quant::dot_i8(row, query)
}

/// Konstanten einer Anfrage für [`estimate_block`] und [`bounds_block`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BoundParams {
    /// `<r, q_r> ≈ inv * (step * (2 acc - offset))`.
    pub step: f32,
    pub offset: f32,
    /// `D` und `D - 1`.
    pub d: f32,
    pub d1: f32,
    /// `|q_r|^2`.
    pub q2: f32,
    /// `eps^2` und `(eps * |e|)^2` (Quantisierungsrest der Anfrage).
    pub eps2: f32,
    pub qe2: f32,
    /// Anteil des Schwerpunkts: `base - half_beta * |r|^2`. Ohne Schwerpunkt beide 0.
    pub base: f32,
    pub half_beta: f32,
}

impl BoundParams {
    /// (Schätzer des Restanteils, `|r|^2`, Anteil des Schwerpunkts)
    #[inline(always)]
    fn parts(&self, inv: f32, gam: f32, acc: u16) -> (f32, f32, f32) {
        let t = inv * (self.step * (2.0 * f32::from(acc) - self.offset));
        let r2 = self.d * inv * inv - self.d1 * gam * gam;
        (t, r2, self.base - self.half_beta * r2)
    }
}

type Row = [f32; BLOCK];

#[inline(always)]
fn estimate_body(p: &BoundParams, inv: &Row, gam: &Row, acc: &[u16; BLOCK], est: &mut Row) {
    for i in 0..BLOCK {
        let (t, _, c) = p.parts(inv[i], gam[i], acc[i]);
        est[i] = t + c;
    }
}

#[inline(always)]
fn bounds_body(p: &BoundParams, inv: &Row, gam: &Row, acc: &[u16; BLOCK], ub: &mut Row) {
    for i in 0..BLOCK {
        let (t, r2, c) = p.parts(inv[i], gam[i], acc[i]);
        let r2 = r2.max(1e-30);
        let k = p.eps2 * gam[i] * gam[i] / r2;
        let k1 = 1.0 + k;
        let disc = (k * (r2 * p.q2 * k1 - t * t)).max(0.0);
        ub[i] = c + t / k1 + (disc / (k1 * k1) + p.qe2 * inv[i] * inv[i]).sqrt();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn estimate_avx2(p: &BoundParams, inv: &Row, gam: &Row, acc: &[u16; BLOCK], est: &mut Row) {
    estimate_body(p, inv, gam, acc, est)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn bounds_avx2(p: &BoundParams, inv: &Row, gam: &Row, acc: &[u16; BLOCK], ub: &mut Row) {
    bounds_body(p, inv, gam, acc, ub)
}

/// Schätzer je Zeile eines Blocks.
#[inline]
pub(crate) fn estimate_block(p: &BoundParams, inv: &Row, gam: &Row, acc: &[u16; BLOCK], est: &mut Row) {
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: AVX2 ist eben erkannt; der Rumpf ist sicherer Code.
        #[allow(unsafe_code)]
        return unsafe { estimate_avx2(p, inv, gam, acc, est) };
    }
    estimate_body(p, inv, gam, acc, est)
}

/// Obere Schranke je Zeile (Herleitung: Moduldoku von [`crate::rabitq`]).
#[inline]
pub(crate) fn bounds_block(p: &BoundParams, inv: &Row, gam: &Row, acc: &[u16; BLOCK], ub: &mut Row) {
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: AVX2 ist eben erkannt; der Rumpf ist sicherer Code.
        #[allow(unsafe_code)]
        return unsafe { bounds_avx2(p, inv, gam, acc, ub) };
    }
    bounds_body(p, inv, gam, acc, ub)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(seed: u64, n: usize) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (s >> 56) as u8
            })
            .collect()
    }

    #[test]
    fn scan_paths_agree_up_to_the_overflow_limit() {
        for dim in [128usize, 384, 768, 1024, 4096] {
            let n = dim / 8 * 32;
            let codes = bytes(dim as u64, n);
            let lut: Vec<u8> = bytes(7, n).iter().map(|b| b % 61).collect();
            let (mut a, mut b) = ([0u16; BLOCK], [0u16; BLOCK]);
            scan_block(&codes, &lut, &mut a);
            scan_block_portable(&codes, &lut, &mut b);
            assert_eq!(a, b, "dim {dim}");
            // Schlimmster Fall: alle Tabellenwerte 60.
            scan_block(&codes, &vec![60u8; n], &mut a);
            assert!(a.iter().all(|&x| usize::from(x) == 15 * dim));
        }
    }

    #[test]
    fn dot_paths_agree() {
        for n in [0usize, 1, 31, 64, 384, 1024] {
            let a = bytes(3, n);
            let b: Vec<i8> = bytes(9, n).iter().map(|&x| x as i8).collect();
            assert_eq!(dot_i8(&a, &b), quant::dot_i8(&a, &b));
        }
    }

    #[test]
    fn float_paths_agree_bitwise() {
        let p = BoundParams {
            step: 0.01,
            offset: 5760.0,
            d: 384.0,
            d1: 383.0,
            q2: 1.0,
            eps2: 9.0,
            qe2: 0.1,
            base: 0.7,
            half_beta: 0.4,
        };
        let r = bytes(5, 3 * BLOCK);
        let inv: Row = std::array::from_fn(|i| f32::from(r[i]) * 3e-4);
        let gam: Row = std::array::from_fn(|i| f32::from(r[BLOCK + i]) * 2e-4);
        let acc: [u16; BLOCK] = std::array::from_fn(|i| 2000 + 8 * u16::from(r[2 * BLOCK + i]));
        let (mut a, mut b) = ([0f32; BLOCK], [0f32; BLOCK]);
        bounds_block(&p, &inv, &gam, &acc, &mut a);
        bounds_body(&p, &inv, &gam, &acc, &mut b);
        assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        estimate_block(&p, &inv, &gam, &acc, &mut a);
        estimate_body(&p, &inv, &gam, &acc, &mut b);
        assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
    }

    /// Reiner Rechendurchsatz im Cache: 4096 Vektoren, Varianten abwechselnd, bester Lauf.
    /// `cargo test --release -p cortex-store --lib -- --ignored --nocapture`
    #[test]
    #[ignore = "Messlauf"]
    fn kernel_throughput_in_cache() {
        use std::hint::black_box;
        const N: usize = 4096;
        println!(
            "| dim | Hamming (skalar, bisher) | 4-Bit-Tabelle portabel | 4-Bit-Tabelle {} | int8 {} |",
            kernel_name(),
            kernel_name()
        );
        println!("|---:|---:|---:|---:|---:|");
        for dim in [384usize, 768, 1024] {
            let stride = dim / 8;
            let codes = bytes(1, stride * N);
            let lut: Vec<u8> = bytes(2, stride * BLOCK).iter().map(|b| b % 61).collect();
            let query: Vec<u64> = (0..stride as u64 / 8).map(|i| i * 0x9E37_79B9).collect();
            let i8s = bytes(3, dim * 512);
            let q8: Vec<i8> = bytes(4, dim).iter().map(|&b| b as i8).collect();
            let mut best = [f64::MAX; 4];
            let mut acc = [0u16; BLOCK];
            for _ in 0..300 {
                let mut time = |slot: usize, n: usize, f: &mut dyn FnMut()| {
                    let t = std::time::Instant::now();
                    f();
                    best[slot] = best[slot].min(t.elapsed().as_nanos() as f64 / n as f64);
                };
                time(0, N, &mut || {
                    codes.chunks_exact(stride).for_each(|r| {
                        black_box(quant::hamming(r, &query));
                    })
                });
                time(1, N, &mut || {
                    codes.chunks_exact(stride * BLOCK).for_each(|b| {
                        scan_block_portable(b, &lut, &mut acc);
                        black_box(&acc);
                    })
                });
                time(2, N, &mut || {
                    codes.chunks_exact(stride * BLOCK).for_each(|b| {
                        scan_block(b, &lut, &mut acc);
                        black_box(&acc);
                    })
                });
                time(3, 512, &mut || {
                    i8s.chunks_exact(dim).for_each(|r| {
                        black_box(dot_i8(r, &q8));
                    })
                });
            }
            println!(
                "| {dim} | {:.2} ns | {:.2} ns | {:.2} ns | {:.2} ns |",
                best[0], best[1], best[2], best[3]
            );
        }
    }
}
