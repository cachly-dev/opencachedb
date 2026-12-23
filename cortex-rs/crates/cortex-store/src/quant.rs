//! Quantisierung: f32-Vektor -> 1-Bit-Vorzeichenvektor + int8 mit Skala.
//!
//! * Bit `i` ist gesetzt, wenn `v[i] > 0`. Bits liegen LSB-zuerst: Bit `i`
//!   steht in Byte `i / 8`, Bitposition `i % 8`. Acht Bytes als `u64` in
//!   Little-Endian gelesen ergeben damit Wort `j` mit Bit `i % 64` für
//!   `i = 64 j + (i % 64)`.
//! * int8: `scale = max |v| / 127`, `q[i] = round(v[i] / scale)`. Ein
//!   Nullvektor bekommt `scale = 0` und lauter Nullen.
//!
//! Die Kernschleifen ([`hamming`], [`dot_i8`]) arbeiten auf Byte-Slices aus
//! dem mmap und allokieren nichts.

/// Anzahl Bytes für `dim` Bits, aufgerundet auf volle `u64`-Wörter.
pub(crate) fn bin_stride(dim: u32) -> u32 {
    (dim.div_ceil(64)) * 8
}

/// Anzahl Bytes einer int8-Zeile, aufgerundet auf eine volle Cacheline (64).
pub(crate) fn i8_stride(dim: u32) -> u32 {
    dim.div_ceil(64) * 64
}

/// Schreibt die Bitzeile von `v` nach `out` (Länge = `bin_stride`).
pub(crate) fn encode_bits(v: &[f32], out: &mut [u8]) {
    out.fill(0);
    for (i, &x) in v.iter().enumerate() {
        if x > 0.0 {
            out[i / 8] |= 1 << (i % 8);
        }
    }
}

/// Schreibt die int8-Zeile von `v` nach `out` (Länge = `i8_stride`), liefert die Skala.
pub(crate) fn encode_i8(v: &[f32], out: &mut [u8]) -> f32 {
    out.fill(0);
    let max = v.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    if max == 0.0 {
        return 0.0;
    }
    let scale = max / 127.0;
    for (o, &x) in out.iter_mut().zip(v) {
        let q = (x / scale).round().clamp(-127.0, 127.0) as i8;
        *o = q as u8;
    }
    scale
}

/// Hamming-Abstand zwischen einer Bitzeile aus dem Slab und der Anfrage.
#[inline]
pub(crate) fn hamming(row: &[u8], query: &[u64]) -> u32 {
    row.chunks_exact(8)
        .zip(query)
        .map(|(c, &q)| {
            let mut w = [0u8; 8];
            w.copy_from_slice(c);
            (u64::from_le_bytes(w) ^ q).count_ones()
        })
        .sum()
}

/// Skalarprodukt zweier int8-Zeilen (als Bytes gespeichert).
#[inline]
pub(crate) fn dot_i8(row: &[u8], query: &[i8]) -> i32 {
    row.iter()
        .zip(query)
        .map(|(&a, &b)| i32::from(a as i8) * i32::from(b))
        .sum()
}

/// Eine vorbereitete Anfrage. Einmal bauen, beliebig oft suchen: die Suche
/// selbst allokiert nichts.
#[derive(Clone, Debug)]
pub struct Query {
    pub(crate) bits: Vec<u64>,
    pub(crate) q8: Vec<i8>,
    pub(crate) scale: f32,
    pub(crate) dim: u32,
}

impl Query {
    /// Quantisiert `v`. Die Länge muss der Dimension des Mandanten entsprechen
    /// (geprüft bei der Suche).
    pub fn new(v: &[f32]) -> Query {
        let dim = v.len() as u32;
        let mut bytes = vec![0u8; bin_stride(dim) as usize];
        encode_bits(v, &mut bytes);
        let bits = bytes
            .chunks_exact(8)
            .map(|c| {
                let mut w = [0u8; 8];
                w.copy_from_slice(c);
                u64::from_le_bytes(w)
            })
            .collect();
        let mut q = vec![0u8; i8_stride(dim) as usize];
        let scale = encode_i8(v, &mut q);
        let q8 = q.into_iter().map(|b| b as i8).collect();
        Query { bits, q8, scale, dim }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strides_are_aligned() {
        assert_eq!(bin_stride(384), 48);
        assert_eq!(bin_stride(1), 8);
        assert_eq!(bin_stride(65), 16);
        assert_eq!(i8_stride(384), 384);
        assert_eq!(i8_stride(100), 128);
    }

    #[test]
    fn hamming_matches_naive() {
        let a: Vec<f32> = (0..130).map(|i| if i % 3 == 0 { 1.0 } else { -1.0 }).collect();
        let b: Vec<f32> = (0..130).map(|i| if i % 5 == 0 { 1.0 } else { -1.0 }).collect();
        let mut row = vec![0u8; bin_stride(130) as usize];
        encode_bits(&a, &mut row);
        let q = Query::new(&b);
        let naive = a.iter().zip(&b).filter(|(x, y)| (**x > 0.0) != (**y > 0.0)).count() as u32;
        assert_eq!(hamming(&row, &q.bits), naive);
    }

    #[test]
    fn int8_roundtrip_is_close() {
        let v: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) / 10.0).collect();
        let mut row = vec![0u8; 64];
        let s = encode_i8(&v, &mut row);
        for (i, &x) in v.iter().enumerate() {
            let back = f32::from(row[i] as i8) * s;
            assert!((back - x).abs() <= s / 2.0 + 1e-6);
        }
        let q = Query::new(&v);
        let exact: f32 = v.iter().map(|x| x * x).sum();
        let approx = dot_i8(&row, &q.q8) as f32 * s * q.scale;
        assert!((exact - approx).abs() / exact < 0.01, "{exact} vs {approx}");
    }

    #[test]
    fn zero_vector_has_zero_scale() {
        let mut row = vec![1u8; 64];
        assert_eq!(encode_i8(&[0.0; 10], &mut row), 0.0);
        assert!(row.iter().all(|&b| b == 0));
    }
}
