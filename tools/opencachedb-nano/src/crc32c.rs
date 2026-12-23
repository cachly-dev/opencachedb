//! CRC-32C (Castagnoli), one table lookup per byte. The 1 KB table is constant and stays in flash.

const TABLE: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { c >> 1 ^ 0x82f6_3b78 } else { c >> 1 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
};

/// CRC-32C of the parts as if they were one buffer.
pub fn crc32c(parts: &[&[u8]]) -> u32 {
    let mut c = !0u32;
    for b in parts.iter().copied().flatten() {
        c = c >> 8 ^ TABLE[(c as u8 ^ b) as usize];
    }
    !c
}

#[cfg(test)]
mod tests {
    use super::crc32c;

    /// Check value of the CRC catalogue and two vectors of RFC 3720, B.4.
    #[test]
    fn known_vectors() {
        assert_eq!(crc32c(&[b"123456789"]), 0xe306_9283);
        assert_eq!(crc32c(&[b"1234", b"", b"56789"]), 0xe306_9283);
        assert_eq!(crc32c(&[&[0; 32]]), 0x8a91_36aa);
        assert_eq!(crc32c(&[&[0xff; 32]]), 0x62a8_ab43);
    }
}
