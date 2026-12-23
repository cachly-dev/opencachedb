//! Schnellpfad fuer Duplikat- und Negativ-Abfragen in O(1).
//!
//! * [`Xor8`] (Graf & Lemire 2020): statisch, aus einer festen Schluesselmenge
//!   gebaut, ~9,84 Bit je Schluessel (`1,23 * 8`), 3 Speicherzugriffe,
//!   theoretische Falsch-Positiv-Rate `2^-8 = 0,39 %`. Fuer eingefrorene
//!   Segmente: "Steht dieser Inhalt sicher NICHT im Speicher?".
//! * [`BlockedBloom`]: einfuegbar, 512-Bit-Bloecke (eine Cache-Zeile je
//!   Abfrage), `K = 7` Bits je Schluessel. Fuer den Ingest: "Habe ich das
//!   eben schon gesehen?".
//!
//! Beide arbeiten auf 64-Bit-Hashes; [`hash64`] liefert einen fuer Bytes.
//! Ein Treffer heisst "vielleicht enthalten" (dann exakt nachpruefen), ein
//! Nicht-Treffer heisst "sicher nicht enthalten". Die gemessene Rate steht in
//! `tests/bench.rs` (`filter_fpr_and_latency`) und in der PR-Beschreibung.

#[inline]
fn fmix64(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^ (h >> 33)
}

/// 64-Bit-Hash fuer Bytes (nicht kryptografisch; deterministisch auf jeder Plattform).
pub fn hash64(bytes: &[u8]) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut h = 0x243F_6A88_85A3_08D3 ^ (bytes.len() as u64).wrapping_mul(K);
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        let v = u64::from_le_bytes(c.try_into().expect("8 Byte"));
        h = (h ^ fmix64(v)).rotate_left(27).wrapping_mul(K);
    }
    let rest = chunks.remainder();
    if !rest.is_empty() {
        let mut buf = [0u8; 8];
        buf[..rest.len()].copy_from_slice(rest);
        h = (h ^ fmix64(u64::from_le_bytes(buf))).rotate_left(27).wrapping_mul(K);
    }
    fmix64(h)
}

#[inline]
fn reduce(x: u32, n: u32) -> u32 {
    ((x as u64 * n as u64) >> 32) as u32
}

/// Statischer Xor-Filter mit 8-Bit-Fingerabdruecken.
pub struct Xor8 {
    seed: u64,
    block_len: u32,
    fp: Vec<u8>,
}

impl Xor8 {
    /// Baut den Filter. Doppelte Schluessel sind erlaubt (werden entfernt).
    pub fn build(keys: &[u64]) -> Self {
        let mut keys = keys.to_vec();
        keys.sort_unstable();
        keys.dedup();
        let n = keys.len();
        let capacity = ((32.0 + 1.23 * n as f64).ceil() as usize).div_ceil(3) * 3;
        let block_len = (capacity / 3) as u32;
        let mut xormask = vec![0u64; capacity];
        let mut count = vec![0u32; capacity];
        let mut queue: Vec<u32> = Vec::with_capacity(capacity);
        let mut stack: Vec<(u64, u32)> = Vec::with_capacity(n);
        let mut seed_state = 0x5EED_u64;
        loop {
            seed_state = fmix64(seed_state.wrapping_add(0x9E37_79B9_7F4A_7C15));
            let seed = seed_state;
            xormask.fill(0);
            count.fill(0);
            queue.clear();
            stack.clear();
            for &k in &keys {
                let h = fmix64(k.wrapping_add(seed));
                for i in slots(h, block_len) {
                    xormask[i as usize] ^= h;
                    count[i as usize] += 1;
                }
            }
            queue.extend((0..capacity as u32).filter(|&i| count[i as usize] == 1));
            while let Some(i) = queue.pop() {
                if count[i as usize] != 1 {
                    continue;
                }
                let h = xormask[i as usize];
                stack.push((h, i));
                for j in slots(h, block_len) {
                    xormask[j as usize] ^= h;
                    count[j as usize] -= 1;
                    if count[j as usize] == 1 {
                        queue.push(j);
                    }
                }
            }
            if stack.len() == n {
                let mut fp = vec![0u8; capacity];
                for &(h, i) in stack.iter().rev() {
                    let [a, b, c] = slots(h, block_len);
                    // fp[i] ist hier noch 0 und steht selbst unter a, b, c.
                    fp[i as usize] = fingerprint(h) ^ fp[a as usize] ^ fp[b as usize] ^ fp[c as usize];
                }
                return Xor8 { seed, block_len, fp };
            }
        }
    }

    /// `false` = sicher nicht enthalten; `true` = vielleicht enthalten.
    #[inline]
    pub fn contains(&self, key: u64) -> bool {
        let h = fmix64(key.wrapping_add(self.seed));
        let [a, b, c] = slots(h, self.block_len);
        fingerprint(h) == self.fp[a as usize] ^ self.fp[b as usize] ^ self.fp[c as usize]
    }

    pub fn bytes(&self) -> usize {
        self.fp.len()
    }
}

#[inline]
fn fingerprint(h: u64) -> u8 {
    (h ^ (h >> 32)) as u8
}

#[inline]
fn slots(h: u64, bl: u32) -> [u32; 3] {
    [
        reduce(h as u32, bl),
        reduce(h.rotate_left(21) as u32, bl) + bl,
        reduce(h.rotate_left(42) as u32, bl) + 2 * bl,
    ]
}

const BLOOM_K: u32 = 7;

/// Einfuegbarer, geblockter Bloom-Filter (512-Bit-Bloecke, K = 7).
pub struct BlockedBloom {
    blocks: Vec<[u64; 8]>,
}

impl BlockedBloom {
    /// Platz fuer `expected` Schluessel mit `bits_per_key` Bit je Schluessel.
    pub fn new(expected: usize, bits_per_key: usize) -> Self {
        let n = (expected * bits_per_key).div_ceil(512).max(1);
        BlockedBloom {
            blocks: vec![[0; 8]; n],
        }
    }

    #[inline]
    fn locate(&self, key: u64) -> (usize, u64) {
        let h = fmix64(key);
        let b = reduce((h >> 32) as u32, self.blocks.len() as u32) as usize;
        (b, fmix64(h ^ 0x6A09_E667_F3BC_C909))
    }

    /// Fuegt `key` ein. Liefert `true`, wenn er vorher schon "vielleicht
    /// enthalten" war (Duplikat-Pruefung und Einfuegen in einem Zugriff).
    #[inline]
    pub fn insert(&mut self, key: u64) -> bool {
        let (b, h) = self.locate(key);
        let blk = &mut self.blocks[b];
        let mut present = true;
        for i in 0..BLOOM_K {
            let p = (h >> (9 * i)) as usize & 511;
            let m = 1u64 << (p & 63);
            present &= blk[p >> 6] & m != 0;
            blk[p >> 6] |= m;
        }
        present
    }

    /// `false` = sicher nicht enthalten; `true` = vielleicht enthalten.
    #[inline]
    pub fn contains(&self, key: u64) -> bool {
        let (b, h) = self.locate(key);
        let blk = &self.blocks[b];
        (0..BLOOM_K).all(|i| {
            let p = (h >> (9 * i)) as usize & 511;
            blk[p >> 6] & (1u64 << (p & 63)) != 0
        })
    }

    pub fn bytes(&self) -> usize {
        self.blocks.len() * 64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::Rng;

    #[test]
    fn xor8_no_false_negatives_and_low_fpr() {
        let mut rng = Rng::new(9);
        let keys: Vec<u64> = (0..20_000).map(|_| rng.next_u64()).collect();
        let f = Xor8::build(&keys);
        assert!(keys.iter().all(|&k| f.contains(k)));
        let fp = (0..100_000).filter(|_| f.contains(rng.next_u64())).count();
        // Erwartet ~390; 5 Sigma Spielraum.
        assert!(fp < 520, "fp = {fp}");
        assert!((f.bytes() as f64 / keys.len() as f64) < 1.3);
    }

    #[test]
    fn xor8_edge_cases() {
        let f = Xor8::build(&[]);
        assert!(f.bytes() > 0);
        let f = Xor8::build(&[7, 7, 7, 1]);
        assert!(f.contains(7) && f.contains(1));
    }

    #[test]
    fn bloom_insert_reports_duplicates() {
        let mut b = BlockedBloom::new(10_000, 10);
        let mut rng = Rng::new(10);
        let keys: Vec<u64> = (0..10_000).map(|_| rng.next_u64()).collect();
        let mut dup_first = 0;
        for &k in &keys {
            dup_first += b.insert(k) as usize;
        }
        assert!(dup_first < 200, "{dup_first}");
        assert!(keys.iter().all(|&k| b.contains(k) && b.insert(k)));
    }

    #[test]
    fn hash_is_stable() {
        assert_eq!(hash64(b""), hash64(b""));
        assert_ne!(hash64(b"a"), hash64(b"b"));
        assert_ne!(hash64(b"abcdefgh"), hash64(b"abcdefgh\0"));
        // Festwert: aendert sich der Hash, passen gespeicherte Filter nicht mehr.
        assert_eq!(hash64(b"cortex"), 12_924_645_177_396_649_838);
    }
}
