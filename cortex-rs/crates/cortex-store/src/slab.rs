//! Die Slab-Datei `vectors.slab`: Kopf + Chunks mit Structure-of-Arrays.
//!
//! Das Layout ist in `README.md` dieses Crates festgehalten (Abschnitt
//! "Slab-Layout v1"). Hier steht alles `unsafe` des Crates, das Dateien per mmap
//! einblendet (das übrige steht in `kernels.rs`).

use std::fs::{File, OpenOptions};
use std::io::Read;
use std::path::Path;

use memmap2::{Mmap, MmapMut};
use sha2::{Digest, Sha256};

use crate::error::{Result, StoreError};
use crate::quant;

/// Kennung am Dateianfang.
pub const MAGIC: [u8; 8] = *b"CXSLAB01";
/// Formatversion dieses Codes.
pub const VERSION: u32 = 1;
/// Länge des Kopfes in Bytes: eine Seite, damit der erste Chunk seitenausgerichtet beginnt.
pub const HEADER_LEN: u64 = 4096;
/// Bytes des Kopfes, die die Prüfsumme abdeckt (davor), die Prüfsumme steht direkt dahinter.
const CHECKSUM_AT: usize = 120;
/// Alle Abschnitte beginnen auf einer Cacheline.
pub const ALIGN: u64 = 64;
/// Chunks sind ein Vielfaches der Seitengröße.
const CHUNK_ALIGN: u64 = 4096;
/// `valid_until` eines offenen (noch gültigen) Eintrags.
pub const OPEN: i64 = i64::MAX;

/// Zustand im Kopf.
pub const STATE_CLEAN: u32 = 1;
pub const STATE_DIRTY: u32 = 2;

fn align(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}

/// Lage der Spalten innerhalb eines Chunks. Rein aus `dim` und `chunk_rows` berechnet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub dim: u32,
    pub chunk_rows: u32,
    pub bin_stride: u32,
    pub i8_stride: u32,
    pub off_bits: u64,
    pub off_i8: u64,
    pub off_scale: u64,
    pub off_valid_from: u64,
    pub off_valid_until: u64,
    pub chunk_bytes: u64,
}

impl Geometry {
    pub fn new(dim: u32, chunk_rows: u32) -> Result<Geometry> {
        if dim == 0 || dim > 65_536 {
            return Err(StoreError::Geometry("dim muss in 1..=65536 liegen"));
        }
        if chunk_rows == 0 || chunk_rows > 1 << 20 || !chunk_rows.is_multiple_of(64) {
            return Err(StoreError::Geometry(
                "chunk_rows muss ein Vielfaches von 64 in 64..=2^20 sein",
            ));
        }
        let rows = u64::from(chunk_rows);
        let bin_stride = quant::bin_stride(dim);
        let i8_stride = quant::i8_stride(dim);
        let off_bits = 0;
        let off_i8 = align(off_bits + rows * u64::from(bin_stride), ALIGN);
        let off_scale = align(off_i8 + rows * u64::from(i8_stride), ALIGN);
        let off_valid_from = align(off_scale + rows * 4, ALIGN);
        let off_valid_until = align(off_valid_from + rows * 8, ALIGN);
        let chunk_bytes = align(off_valid_until + rows * 8, CHUNK_ALIGN);
        Ok(Geometry {
            dim,
            chunk_rows,
            bin_stride,
            i8_stride,
            off_bits,
            off_i8,
            off_scale,
            off_valid_from,
            off_valid_until,
            chunk_bytes,
        })
    }

    /// Byte-Offset des Chunks `c` in der Datei.
    #[inline]
    pub fn chunk_base(&self, c: u64) -> u64 {
        HEADER_LEN + c * self.chunk_bytes
    }
}

/// Der dekodierte Kopf.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub geo: Geometry,
    pub state: u32,
    /// Zeilenzahl beim letzten sauberen Schließen.
    pub rows: u64,
    /// Angelegte Chunks.
    pub chunks: u64,
    /// redb-Schreibepoche beim letzten sauberen Schließen.
    pub epoch: u64,
}

pub(crate) fn put_u32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}
pub(crate) fn put_u64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}
pub(crate) fn get_u32(b: &[u8], at: usize) -> u32 {
    let mut w = [0u8; 4];
    w.copy_from_slice(&b[at..at + 4]);
    u32::from_le_bytes(w)
}
pub(crate) fn get_u64(b: &[u8], at: usize) -> u64 {
    let mut w = [0u8; 8];
    w.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(w)
}
pub(crate) fn get_i64(b: &[u8], at: usize) -> i64 {
    get_u64(b, at) as i64
}

fn checksum(b: &[u8]) -> u64 {
    let d = Sha256::digest(&b[..CHECKSUM_AT]);
    get_u64(&d, 0)
}

impl Header {
    pub fn encode(&self) -> [u8; 128] {
        let g = &self.geo;
        let mut b = [0u8; 128];
        b[0..8].copy_from_slice(&MAGIC);
        put_u32(&mut b, 8, VERSION);
        put_u32(&mut b, 12, HEADER_LEN as u32);
        put_u32(&mut b, 16, g.dim);
        put_u32(&mut b, 20, g.chunk_rows);
        put_u32(&mut b, 24, g.bin_stride);
        put_u32(&mut b, 28, g.i8_stride);
        put_u64(&mut b, 32, g.chunk_bytes);
        put_u64(&mut b, 40, g.off_i8);
        put_u64(&mut b, 48, g.off_scale);
        put_u64(&mut b, 56, g.off_valid_from);
        put_u64(&mut b, 64, g.off_valid_until);
        put_u32(&mut b, 72, self.state);
        put_u64(&mut b, 80, self.rows);
        put_u64(&mut b, 88, self.chunks);
        put_u64(&mut b, 96, self.epoch);
        let c = checksum(&b);
        put_u64(&mut b, CHECKSUM_AT, c);
        b
    }

    /// Prüft Kennung, Version, Prüfsumme und Geometrie gegen die Dateilänge.
    pub fn decode(b: &[u8], file_len: u64) -> Result<Header> {
        if (b.len() as u64) < HEADER_LEN || file_len < HEADER_LEN {
            return Err(StoreError::Truncated {
                expected: HEADER_LEN,
                actual: file_len,
            });
        }
        if b[0..8] != MAGIC {
            return Err(StoreError::BadMagic);
        }
        let version = get_u32(b, 8);
        if version != VERSION {
            return Err(StoreError::UnsupportedVersion(version));
        }
        if get_u64(b, CHECKSUM_AT) != checksum(b) {
            return Err(StoreError::HeaderChecksum);
        }
        if u64::from(get_u32(b, 12)) != HEADER_LEN {
            return Err(StoreError::Geometry("Kopflänge"));
        }
        let geo = Geometry::new(get_u32(b, 16), get_u32(b, 20))?;
        let stored = (
            get_u32(b, 24),
            get_u32(b, 28),
            get_u64(b, 32),
            get_u64(b, 40),
            get_u64(b, 48),
            get_u64(b, 56),
            get_u64(b, 64),
        );
        let expect = (
            geo.bin_stride,
            geo.i8_stride,
            geo.chunk_bytes,
            geo.off_i8,
            geo.off_scale,
            geo.off_valid_from,
            geo.off_valid_until,
        );
        if stored != expect {
            return Err(StoreError::Geometry("Offsets passen nicht zu dim/chunk_rows"));
        }
        let state = get_u32(b, 72);
        if state != STATE_CLEAN && state != STATE_DIRTY {
            return Err(StoreError::Geometry("Zustand"));
        }
        let h = Header {
            geo,
            state,
            rows: get_u64(b, 80),
            chunks: get_u64(b, 88),
            epoch: get_u64(b, 96),
        };
        let need = h
            .chunks
            .checked_mul(geo.chunk_bytes)
            .and_then(|x| x.checked_add(HEADER_LEN))
            .ok_or(StoreError::Geometry("Chunkzahl"))?;
        if file_len < need {
            return Err(StoreError::Truncated {
                expected: need,
                actual: file_len,
            });
        }
        if h.rows > h.chunks * u64::from(geo.chunk_rows) {
            return Err(StoreError::Geometry("mehr Zeilen als Chunks"));
        }
        Ok(h)
    }
}

/// Liest nur den Kopf einer Slab-Datei (ohne Sperre, ohne mmap).
pub(crate) fn read_header(path: &Path) -> Result<Header> {
    crate::store::regular(path)?;
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut b = Vec::with_capacity(HEADER_LEN as usize);
    file.by_ref().take(HEADER_LEN).read_to_end(&mut b)?;
    Header::decode(&b, len)
}

/// Die eingeblendete Slab-Datei.
pub(crate) struct Slab {
    file: File,
    map: MmapMut,
    pub header: Header,
}

/// Blendet `file` schreibbar ein.
#[allow(unsafe_code)]
pub(crate) fn map_file(file: &File) -> Result<MmapMut> {
    // SAFETY: `memmap2` verlangt, dass niemand die Datei verändert oder kürzt,
    // solange die Abbildung lebt. Das sichern wir so ab:
    //  * `Slab::open` nimmt vorher eine exklusive Dateisperre (`File::try_lock`);
    //    ein zweiter Prozess, der denselben Mandanten öffnet, scheitert mit
    //    `StoreError::Locked`. Die Sperre lebt so lange wie `file` in `Slab`.
    //  * Innerhalb des Prozesses wird die Datei nur über `Slab` verändert;
    //    `set_len` vergrößert sie ausschließlich, und zwar nur über `&mut self`,
    //    nachdem die alte Abbildung entfernt wurde (`grow`). Es gibt also nie
    //    eine Referenz in einen Bereich, der verschwindet.
    //  * Der Rest des Crates greift nur über die sicheren Slices `&[u8]`/`&mut [u8]`
    //    des `MmapMut` zu, mit Bereichsprüfung.
    // Was die Sperre nicht verhindern kann: ein fremdes Programm, das die
    // Sperre ignoriert und die Datei kürzt (SIGBUS). Das ist eine Betriebsregel
    // (Mandantenverzeichnis gehört dem Dienst), kein Codepfad.
    let map = unsafe { MmapMut::map_mut(file) }?;
    Ok(map)
}

/// Blendet eine abgeleitete Datei nur lesend ein.
#[allow(unsafe_code)]
pub(crate) fn map_readonly(file: &File) -> Result<Mmap> {
    // SAFETY: solche Dateien (`vectors.rbq`) schreibt nur `rabitq_index::write`, und zwar
    // nie an Ort und Stelle: neue Datei daneben, dann `rename`. Die eingeblendete Datei
    // wird also weder verändert noch gekürzt, solange die Abbildung lebt. Der Aufrufer
    // hält außerdem die Mandantensperre des Slabs. Fremde Programme: siehe `map_file`.
    let map = unsafe { Mmap::map(file) }?;
    Ok(map)
}

impl Slab {
    /// Legt eine neue Slab-Datei an (leer, ein Kopf, keine Chunks).
    pub fn create(path: &Path, geo: Geometry) -> Result<Slab> {
        let file = OpenOptions::new().read(true).write(true).create_new(true).open(path)?;
        lock(&file)?;
        file.set_len(HEADER_LEN)?;
        let mut map = map_file(&file)?;
        let header = Header {
            geo,
            state: STATE_CLEAN,
            rows: 0,
            chunks: 0,
            epoch: 0,
        };
        map[..128].copy_from_slice(&header.encode());
        map.flush()?;
        file.sync_all()?;
        Ok(Slab { file, map, header })
    }

    /// Öffnet eine vorhandene Slab-Datei: mmap + Kopfprüfung, sonst nichts.
    pub fn open(path: &Path) -> Result<Slab> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        lock(&file)?;
        let len = file.metadata()?.len();
        if len < HEADER_LEN {
            return Err(StoreError::Truncated {
                expected: HEADER_LEN,
                actual: len,
            });
        }
        let map = map_file(&file)?;
        let header = Header::decode(&map, len)?;
        Ok(Slab { file, map, header })
    }

    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.map
    }

    /// Füllt `out` ab Byte `at` der Datei, ohne Seiten der Abbildung zu berühren.
    ///
    /// Unter Unix per `pread` auf dieselbe Datei. Der Seitencache ist mit der
    /// gemeinsamen Abbildung identisch, frisch geschriebene Zeilen sind also
    /// sichtbar. Sonst Kopie aus der Abbildung.
    pub fn read_at(&self, out: &mut [u8], at: usize) -> Result<()> {
        #[cfg(unix)]
        std::os::unix::fs::FileExt::read_exact_at(&self.file, out, at as u64)?;
        #[cfg(not(unix))]
        out.copy_from_slice(&self.map[at..at + out.len()]);
        Ok(())
    }

    #[inline]
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.map
    }

    /// Schreibt den Kopf und erzwingt ihn auf den Datenträger.
    pub fn write_header(&mut self) -> Result<()> {
        let enc = self.header.encode();
        self.map[..128].copy_from_slice(&enc);
        self.map.flush_range(0, HEADER_LEN as usize)?;
        Ok(())
    }

    /// Sorgt dafür, dass mindestens `rows` Zeilen Platz haben.
    pub fn reserve_rows(&mut self, rows: u64) -> Result<()> {
        let per = u64::from(self.header.geo.chunk_rows);
        let need = rows.div_ceil(per);
        if need <= self.header.chunks {
            return Ok(());
        }
        let len = self.header.geo.chunk_base(need);
        // Erst die alte Abbildung ersetzen, dann vergrößern, dann neu einblenden.
        self.map.flush()?;
        self.map = MmapMut::map_anon(1)?;
        self.file.set_len(len)?;
        self.map = map_file(&self.file)?;
        self.header.chunks = need;
        Ok(())
    }

    /// Alle Seiten auf den Datenträger (msync) und die Dateilänge (fsync).
    pub fn sync(&self) -> Result<()> {
        self.map.flush()?;
        self.file.sync_data()?;
        Ok(())
    }

    /// Größe der Datei in Bytes.
    pub fn file_len(&self) -> u64 {
        self.map.len() as u64
    }
}

pub(crate) fn lock(file: &File) -> Result<()> {
    match file.try_lock() {
        Ok(()) => Ok(()),
        Err(std::fs::TryLockError::WouldBlock) => Err(StoreError::Locked),
        Err(std::fs::TryLockError::Error(e)) => Err(StoreError::Io(e)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_is_cacheline_aligned() {
        for dim in [1, 64, 100, 384, 768, 1024] {
            let g = Geometry::new(dim, 4096).unwrap();
            for off in [g.off_bits, g.off_i8, g.off_scale, g.off_valid_from, g.off_valid_until] {
                assert_eq!(off % ALIGN, 0, "dim {dim}");
            }
            assert_eq!(g.chunk_bytes % 4096, 0);
            assert_eq!(g.bin_stride % 8, 0);
            assert_eq!(g.i8_stride % 64, 0);
        }
    }

    #[test]
    fn layout_384_is_documented_value() {
        // Diese Zahlen stehen so in README.md; ändert sich eine, ist das Format gebrochen.
        let g = Geometry::new(384, 4096).unwrap();
        assert_eq!((g.bin_stride, g.i8_stride), (48, 384));
        assert_eq!(g.off_i8, 196_608);
        assert_eq!(g.off_scale, 1_769_472);
        assert_eq!(g.off_valid_from, 1_785_856);
        assert_eq!(g.off_valid_until, 1_818_624);
        assert_eq!(g.chunk_bytes, 1_851_392);
    }

    #[test]
    fn header_roundtrip_and_rejects() {
        let g = Geometry::new(384, 4096).unwrap();
        let h = Header {
            geo: g,
            state: STATE_CLEAN,
            rows: 7,
            chunks: 1,
            epoch: 3,
        };
        let mut buf = vec![0u8; HEADER_LEN as usize];
        buf[..128].copy_from_slice(&h.encode());
        let len = HEADER_LEN + g.chunk_bytes;
        assert_eq!(Header::decode(&buf, len).unwrap(), h);
        assert!(matches!(
            Header::decode(&buf, HEADER_LEN),
            Err(StoreError::Truncated { .. })
        ));
        let mut bad = buf.clone();
        bad[81] ^= 1;
        assert!(matches!(Header::decode(&bad, len), Err(StoreError::HeaderChecksum)));
        let mut bad = buf.clone();
        bad[0] = b'X';
        assert!(matches!(Header::decode(&bad, len), Err(StoreError::BadMagic)));
        let mut bad = buf.clone();
        bad[8] = 9;
        assert!(matches!(
            Header::decode(&bad, len),
            Err(StoreError::UnsupportedVersion(9))
        ));
    }
}
