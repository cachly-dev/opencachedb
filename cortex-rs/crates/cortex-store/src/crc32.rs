//! CRC-32 (Polynom 0xEDB88320, wie in Ethernet/zlib), acht Tabellen, acht Bytes je Schritt.
//!
//! Warum CRC-32 und nicht BLAKE3: hier geht es um Bitfehler und abgerissene
//! Schreibvorgänge, nicht um Angreifer (gegen die hilft eine Prüfsumme ohne
//! Schlüssel ohnehin nicht). CRC-32 erkennt jeden Bündelfehler bis 32 Bit sicher,
//! braucht 4 Byte und keine weitere Abhängigkeit.

const fn tables() -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 == 1 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut n = 1;
    while n < 8 {
        let mut i = 0;
        while i < 256 {
            let p = t[n - 1][i];
            t[n][i] = (p >> 8) ^ t[0][(p & 0xff) as usize];
            i += 1;
        }
        n += 1;
    }
    t
}

static T: [[u32; 256]; 8] = tables();

/// Fortlaufende Prüfsumme über mehrere Teilstücke.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Crc32(u32);

impl Crc32 {
    pub fn new() -> Crc32 {
        Crc32(!0)
    }

    pub fn update(&mut self, data: &[u8]) {
        let mut c = self.0;
        let mut it = data.chunks_exact(8);
        for b in &mut it {
            let lo = c ^ u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            c = T[7][(lo & 0xff) as usize]
                ^ T[6][(lo >> 8 & 0xff) as usize]
                ^ T[5][(lo >> 16 & 0xff) as usize]
                ^ T[4][(lo >> 24) as usize]
                ^ T[3][b[4] as usize]
                ^ T[2][b[5] as usize]
                ^ T[1][b[6] as usize]
                ^ T[0][b[7] as usize];
        }
        for &b in it.remainder() {
            c = (c >> 8) ^ T[0][((c ^ u32::from(b)) & 0xff) as usize];
        }
        self.0 = c;
    }

    pub fn finish(self) -> u32 {
        !self.0
    }
}

/// Prüfsumme eines Stücks.
pub(crate) fn crc32(data: &[u8]) -> u32 {
    let mut c = Crc32::new();
    c.update(data);
    c.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values_and_split_invariance() {
        // Prüfwert der CRC-Spezifikation für "123456789".
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
        let d: Vec<u8> = (0..1000u32).map(|i| (i * 7 + i / 13) as u8).collect();
        let whole = crc32(&d);
        for cut in [0, 1, 7, 8, 9, 500, 999, 1000] {
            let mut c = Crc32::new();
            c.update(&d[..cut]);
            c.update(&d[cut..]);
            assert_eq!(c.finish(), whole);
        }
    }

    #[test]
    fn every_single_bit_flip_is_detected() {
        let mut d = vec![0x5au8; 512];
        let good = crc32(&d);
        for bit in 0..512 * 8 {
            d[bit / 8] ^= 1 << (bit % 8);
            assert_ne!(crc32(&d), good, "Bit {bit}");
            d[bit / 8] ^= 1 << (bit % 8);
        }
    }
}
