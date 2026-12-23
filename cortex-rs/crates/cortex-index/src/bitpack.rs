//! Bitpacking fester Breite (LSB zuerst) fuer die Posting-Bloecke.
//!
//! Der Lesepfad liest je Wert ein unausgerichtetes `u64`-Fenster. Dafuer muss
//! hinter dem letzten Block mindestens [`PAD`] Byte Platz sein; der Index
//! haengt diese Nullbytes beim Bau an.

/// Nullbytes, die hinter dem gesamten Datenpuffer stehen muessen.
pub const PAD: usize = 8;

/// Kleinste Bitbreite, in die `v` passt (`0` fuer `v == 0`).
#[inline]
pub fn width(v: u32) -> u32 {
    32 - v.leading_zeros()
}

/// Byte, die `n` Werte mit `w` Bit belegen.
#[inline]
pub fn bytes(n: usize, w: u32) -> usize {
    (n * w as usize).div_ceil(8)
}

/// Haengt `vals` mit je `w` Bit an `out` an (`w <= 32`, jeder Wert `< 2^w`).
pub fn pack(vals: &[u32], w: u32, out: &mut Vec<u8>) {
    debug_assert!(w <= 32);
    if w == 0 {
        return;
    }
    let mut acc: u64 = 0;
    let mut bits: u32 = 0;
    for &v in vals {
        debug_assert!(w == 32 || v < (1u32 << w));
        acc |= (v as u64) << bits;
        bits += w;
        while bits >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            bits -= 8;
        }
    }
    if bits > 0 {
        out.push(acc as u8);
    }
}

/// Liest `out.len()` Werte mit je `w` Bit ab `src[0]`. `src` muss bis
/// [`PAD`] Byte hinter das Ende der gepackten Werte reichen.
#[inline]
pub fn unpack(src: &[u8], w: u32, out: &mut [u32]) {
    if w == 0 {
        out.fill(0);
        return;
    }
    let mask: u64 = if w == 32 { u32::MAX as u64 } else { (1u64 << w) - 1 };
    let need = bytes(out.len(), w);
    assert!(src.len() >= need + PAD - 1, "bitpack: Puffer ohne Polster");
    let mut bit = 0usize;
    for o in out.iter_mut() {
        let byte = bit >> 3;
        let mut win = [0u8; 8];
        win.copy_from_slice(&src[byte..byte + 8]);
        *o = ((u64::from_le_bytes(win) >> (bit & 7)) & mask) as u32;
        bit += w as usize;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::Rng;

    #[test]
    fn roundtrip_all_widths() {
        let mut rng = Rng::new(7);
        for w in 0..=32u32 {
            for n in [0usize, 1, 7, 64, 127, 128] {
                let vals: Vec<u32> = (0..n)
                    .map(|_| if w == 0 { 0 } else { (rng.next_u64() as u32) >> (32 - w) })
                    .collect();
                let mut buf = Vec::new();
                pack(&vals, w, &mut buf);
                assert_eq!(buf.len(), bytes(n, w));
                buf.extend_from_slice(&[0; PAD]);
                let mut got = vec![u32::MAX; n];
                unpack(&buf, w, &mut got);
                assert_eq!(got, vals, "w={w} n={n}");
            }
        }
    }

    #[test]
    fn widths() {
        assert_eq!(width(0), 0);
        assert_eq!(width(1), 1);
        assert_eq!(width(255), 8);
        assert_eq!(width(256), 9);
        assert_eq!(width(u32::MAX), 32);
    }
}
