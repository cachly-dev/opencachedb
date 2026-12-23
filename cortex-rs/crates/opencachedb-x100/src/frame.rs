//! Rahmen im WAL und in Prüfpunkten.
//!
//! ```text
//! Marke u64 | CRC32C u32 | Länge u32 | Datei u64 | Nummer u64 | sicher u64 | Zeilen… | Nullen bis 4 KiB
//! ```
//!
//! **Marke** folgt aus dem geheimen Startwert des Ziels: ein Wert, den ein Kunde schreibt, kann keinen Rahmen
//! vortäuschen. **Datei** ist die Nummer des Segments: in einer wiederverwendeten Datei gilt kein alter Rahmen.
//! **sicher** ist die Nummer, unterhalb derer beim Schreiben schon alles bestätigt war. Damit lässt sich nach einem
//! Absturz unterscheiden, ob hinter einer Lücke nur Unbestätigtes fehlt (abschneiden) oder Bestätigtes (melden),
//! obwohl mehrere Rahmen zugleich unterwegs sind.

/// `O_DIRECT` verlangt ganze Blöcke, und ein halb geschriebener Block trifft so nie einen fremden Rahmen.
pub(crate) const BLOCK: usize = 4096;
pub(crate) const HEAD: usize = 40;

/// Versieht `buf[HEAD..HEAD + len]` mit Kopf und Nullen und gibt die Länge auf der Platte zurück.
pub(crate) fn seal(buf: &mut [u8], len: usize, mark: u64, file: u64, no: u64, stable: u64) -> usize {
    let size = (HEAD + len).next_multiple_of(BLOCK);
    buf[HEAD + len..size].fill(0);
    buf[..8].copy_from_slice(&mark.to_le_bytes());
    // Die Länge passt: ein Puffer ist höchstens 1 MiB groß.
    buf[12..16].copy_from_slice(&(len as u32).to_le_bytes());
    buf[16..24].copy_from_slice(&file.to_le_bytes());
    buf[24..32].copy_from_slice(&no.to_le_bytes());
    buf[32..40].copy_from_slice(&stable.to_le_bytes());
    let crc = crc32c::crc32c(&buf[12..HEAD + len]);
    buf[8..12].copy_from_slice(&crc.to_le_bytes());
    size
}

#[derive(Debug)]
pub(crate) struct Frame<'a> {
    pub no: u64,
    pub stable: u64,
    pub body: &'a [u8],
    /// Länge auf der Platte.
    pub size: usize,
}

/// Der Rahmen am Anfang von `b`, wenn er ganz und unbeschädigt ist und zu `file` gehört.
pub(crate) fn read(b: &[u8], mark: u64, file: u64) -> Option<Frame<'_>> {
    let head = b.get(..HEAD)?;
    let u64_at = |i: usize| u64::from_le_bytes(head[i..i + 8].try_into().unwrap_or_default());
    let u32_at = |i: usize| u32::from_le_bytes(head[i..i + 4].try_into().unwrap_or_default());
    if u64_at(0) != mark || u64_at(16) != file {
        return None;
    }
    let len = u32_at(12) as usize;
    let checked = b.get(12..HEAD.checked_add(len)?)?;
    (crc32c::crc32c(checked) == u32_at(8)).then(|| Frame {
        no: u64_at(24),
        stable: u64_at(32),
        body: &b[HEAD..HEAD + len],
        size: (HEAD + len).next_multiple_of(BLOCK),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_flipped_bit_and_every_foreign_file_is_refused() {
        let mut b = vec![0xAA; 2 * BLOCK];
        b[HEAD..HEAD + 5].copy_from_slice(b"hello");
        assert_eq!(seal(&mut b, 5, 77, 3, 9, 8), BLOCK);
        let f = read(&b, 77, 3).unwrap();
        assert_eq!((f.no, f.stable, f.body, f.size), (9, 8, &b"hello"[..], BLOCK));
        assert!(read(&b, 77, 4).is_none() && read(&b, 78, 3).is_none());
        for bit in 0..(HEAD + 5) * 8 {
            let mut c = b.clone();
            c[bit / 8] ^= 1 << (bit % 8);
            assert!(read(&c, 77, 3).is_none(), "Bit {bit}");
        }
    }
}
