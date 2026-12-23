//! `vectors.rbq`: der RaBitQ-Index eines Mandanten, **abgeleitet** aus `vectors.slab`.
//!
//! Vektorzeilen im Slab ändern sich nach dem Commit nie. Der Index deckt die ersten
//! `rows` bestätigten Zeilen ab und kann deshalb nicht veralten, nur zu kurz sein; den
//! Rest liest die Suche als int8. Fehlt die Datei oder ist sie beschädigt, bleiben die
//! Antworten richtig, die Suche wird nur langsamer.
//!
//! Layout (Little-Endian): siehe `README.md`, Abschnitt "RaBitQ-Datei v1".
//!
//! Prüfsummen: Kopf + Segmenttabelle beim Öffnen (wenige hundert Byte), jedes Segment
//! beim ersten Zugriff (die Seiten werden dann ohnehin gelesen), danach nicht mehr.

use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};

use memmap2::Mmap;

use crate::crc32::{crc32, Crc32};
use crate::error::{Result, StoreError};
use crate::kernels::BLOCK;
use crate::rabitq::{self, block_bytes, norm2, put_row, Encoder, Frame, Rotation, UNIT_TOLERANCE};
use crate::slab::{get_u32, get_u64, map_readonly, put_u32, put_u64};
use crate::store::regular;

const MAGIC: [u8; 8] = *b"CXRBQ001";
const VERSION: u32 = 1;
const FIXED: usize = 64;
const CRC_AT: usize = 60;
/// Zeilen je Segment (Einheit von Prüfsumme und Rückfall auf int8).
pub(crate) const SEG_ROWS: usize = 1024;

const UNCHECKED: u8 = 0;
const GOOD: u8 = 1;
const BAD: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Head {
    dim: u32,
    rows: u64,
    epoch: u64,
    /// Zeilen, aus denen der Schwerpunkt stammt.
    trained: u64,
}

impl Head {
    fn segments(&self) -> usize {
        self.rows.div_ceil(SEG_ROWS as u64) as usize
    }

    fn seg_rows(&self, s: usize) -> usize {
        (self.rows as usize - s * SEG_ROWS).min(SEG_ROWS)
    }

    fn center_at(&self) -> usize {
        FIXED + 8 * self.segments()
    }

    fn data_at(&self) -> usize {
        (self.center_at() + 4 * self.dim as usize).next_multiple_of(64)
    }

    fn block(&self) -> usize {
        block_bytes(rabitq::code_dim(self.dim) as usize)
    }

    fn seg_at(&self, s: usize) -> usize {
        self.data_at() + s * (SEG_ROWS / BLOCK) * self.block()
    }

    fn file_len(&self) -> usize {
        self.data_at() + (self.rows as usize).div_ceil(BLOCK) * self.block()
    }

    /// Kopf + Segmenttabelle + Schwerpunkt mit Prüfsumme.
    fn encode(&self, table: &[(u32, u32)], center: &[f32]) -> Vec<u8> {
        let mut b = vec![0u8; self.data_at()];
        b[..8].copy_from_slice(&MAGIC);
        put_u32(&mut b, 8, VERSION);
        put_u32(&mut b, 12, self.dim);
        put_u32(&mut b, 16, SEG_ROWS as u32);
        put_u32(&mut b, 20, rabitq::DEFAULT_ROUNDS);
        put_u64(&mut b, 24, rabitq::DEFAULT_SEED);
        put_u64(&mut b, 32, self.rows);
        put_u64(&mut b, 40, self.epoch);
        put_u64(&mut b, 48, self.trained);
        for (o, c) in b[self.center_at()..].chunks_exact_mut(4).zip(center) {
            o.copy_from_slice(&c.to_le_bytes());
        }
        for (i, (codes, source)) in table.iter().enumerate() {
            put_u32(&mut b, FIXED + 8 * i, *codes);
            put_u32(&mut b, FIXED + 8 * i + 4, *source);
        }
        let c = head_crc(&b);
        put_u32(&mut b, CRC_AT, c);
        b
    }

    fn decode(b: &[u8]) -> Result<Head> {
        let bad = |m| Err(StoreError::Index(m));
        if b.len() < FIXED {
            return bad("Datei kürzer als der Kopf");
        }
        if b[..8] != MAGIC || get_u32(b, 8) != VERSION {
            return bad("Kennung oder Version");
        }
        let h = Head {
            dim: get_u32(b, 12),
            rows: get_u64(b, 32),
            epoch: get_u64(b, 40),
            trained: get_u64(b, 48),
        };
        // Grenzen zuerst: danach können die Längenrechnungen nicht überlaufen.
        if !(2..=rabitq::MAX_CODE_DIM).contains(&h.dim) || h.rows > 1 << 40 {
            return bad("Kopfwerte außerhalb der Grenzen");
        }
        if h.file_len() != b.len() {
            return bad("Dateilänge passt nicht zum Kopf");
        }
        if get_u32(b, CRC_AT) != head_crc(&b[..h.data_at()]) {
            return bad("Prüfsumme des Kopfes");
        }
        if get_u32(b, 16) != SEG_ROWS as u32
            || get_u32(b, 20) != rabitq::DEFAULT_ROUNDS
            || get_u64(b, 24) != rabitq::DEFAULT_SEED
        {
            return bad("andere Segmentgröße oder Rotation");
        }
        Ok(h)
    }
}

fn head_crc(b: &[u8]) -> u32 {
    let mut c = Crc32::new();
    c.update(&b[..CRC_AT]);
    c.update(&b[CRC_AT + 4..]);
    c.finish()
}

/// Woher der Aufbau die Vektoren nimmt: int8-Zeile und Skala einer Zeile im Slab.
pub(crate) trait Source {
    fn row(&self, id: u64) -> (&[u8], f32);
}

/// Prüfsumme der Quellzeilen `first..first + n` (int8 + Skala).
pub(crate) fn source_crc(src: &impl Source, first: u64, n: usize) -> u32 {
    let mut c = Crc32::new();
    for id in first..first + n as u64 {
        let (row, scale) = src.row(id);
        c.update(row);
        c.update(&scale.to_le_bytes());
    }
    c.finish()
}

/// Ergebnis von [`crate::Store::build_rabitq`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BuildReport {
    pub rows: u64,
    /// Unverändert übernommene Segmente.
    pub reused: usize,
    /// Neu kodierte Segmente.
    pub encoded: usize,
    /// Segmente, deren Quelle im Slab seit dem ersten Aufbau verändert ist (Bitfehler).
    /// Ihre alte Prüfsumme bleibt stehen, damit der Schaden weiter gemeldet wird.
    pub source_damaged: Vec<usize>,
}

/// Der geöffnete Index.
pub(crate) struct RabitqIndex {
    map: Mmap,
    head: Head,
    frame: Frame,
    state: Vec<AtomicU8>,
}

impl RabitqIndex {
    pub fn open(path: &Path) -> Result<RabitqIndex> {
        regular(path)?;
        let file = File::open(path)?;
        if file.metadata()?.len() < FIXED as u64 {
            return Err(StoreError::Index("Datei kürzer als der Kopf"));
        }
        let map = map_readonly(&file)?;
        let head = Head::decode(&map)?;
        let center: Vec<f32> = map[head.center_at()..head.center_at() + 4 * head.dim as usize]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // Lauter Nullen = kein Schwerpunkt.
        let frame = Frame::centered(Rotation::standard(head.dim)?, &center)
            .map_err(|_| StoreError::Index("Schwerpunkt nicht endlich"))?;
        let state = (0..head.segments()).map(|_| AtomicU8::new(UNCHECKED)).collect();
        Ok(RabitqIndex {
            map,
            head,
            frame,
            state,
        })
    }

    pub fn frame(&self) -> &Frame {
        &self.frame
    }

    pub fn dim(&self) -> u32 {
        self.head.dim
    }

    pub fn rows(&self) -> u64 {
        self.head.rows
    }

    pub fn epoch(&self) -> u64 {
        self.head.epoch
    }

    pub fn bytes(&self) -> u64 {
        self.map.len() as u64
    }

    pub fn segments(&self) -> usize {
        self.state.len()
    }

    pub fn seg_rows(&self, s: usize) -> usize {
        self.head.seg_rows(s)
    }

    pub fn block_len(&self) -> usize {
        self.head.block()
    }

    fn crcs(&self, s: usize) -> (u32, u32) {
        let at = FIXED + 8 * s;
        (get_u32(&self.map, at), get_u32(&self.map, at + 4))
    }

    fn raw(&self, s: usize) -> &[u8] {
        let at = self.head.seg_at(s);
        &self.map[at..at + self.head.seg_rows(s).div_ceil(BLOCK) * self.head.block()]
    }

    /// Liest das Segment neu und vergleicht die Prüfsumme.
    pub fn check(&self, s: usize) -> bool {
        let ok = crc32(self.raw(s)) == self.crcs(s).0;
        self.state[s].store(if ok { GOOD } else { BAD }, Ordering::Relaxed);
        ok
    }

    /// Die Blöcke von Segment `s`, oder `None`, wenn es beschädigt ist.
    #[inline]
    pub fn segment(&self, s: usize) -> Option<&[u8]> {
        let ok = match self.state[s].load(Ordering::Relaxed) {
            GOOD => true,
            BAD => false,
            _ => self.check(s),
        };
        ok.then(|| self.raw(s))
    }

    /// Stimmt die Quelle im Slab noch mit der beim Aufbau überein?
    pub fn source_ok(&self, s: usize, src: &impl Source) -> bool {
        source_crc(src, (s * SEG_ROWS) as u64, self.seg_rows(s)) == self.crcs(s).1
    }
}

/// Zurückgerechnete Zeile (int8 * Skala).
fn load(src: &impl Source, id: u64, v: &mut [f32]) {
    let (row, scale) = src.row(id);
    v.iter_mut()
        .zip(row)
        .for_each(|(o, &b)| *o = f32::from(b as i8) * scale);
}

/// Schwerpunkt mit einem Vektor beliebiger Länge ist falsch, nicht nur ungenau.
/// Nullvektoren und beschädigte Zeilen zählen nicht: sie haben ohnehin keine Richtung.
fn unit(n2: f64) -> bool {
    !n2.is_finite() || n2 == 0.0 || (n2 - 1.0).abs() <= UNIT_TOLERANCE
}

/// Mittelwert aller Zeilen, oder Nullen, wenn eine Zeile kein Einheitsvektor ist.
fn train(src: &impl Source, dim: usize, rows: u64) -> Vec<f32> {
    let (mut v, mut sum, mut n) = (vec![0.0f32; dim], vec![0.0f64; dim], 0u64);
    for id in 0..rows {
        load(src, id, &mut v);
        let n2 = norm2(&v);
        if !unit(n2) {
            return vec![0.0; dim];
        }
        if n2 > 0.0 && n2.is_finite() {
            sum.iter_mut().zip(&v).for_each(|(s, &x)| *s += f64::from(x));
            n += 1;
        }
    }
    sum.iter().map(|s| (s / n.max(1) as f64) as f32).collect()
}

/// Schreibt den Index für `rows` Zeilen neu (Hilfsdatei, fsync, `rename`, fsync des
/// Verzeichnisses): ein Absturz hinterlässt entweder die alte oder die neue Datei.
/// Volle, unbeschädigte Segmente aus `old` werden übernommen, solange dessen Schwerpunkt
/// noch taugt: neu bestimmt wird er, wenn sich der Bestand vervierfacht hat oder ein
/// neuer Vektor kein Einheitsvektor ist. Heap: ein Segment.
pub(crate) fn write(
    path: &Path,
    dim: u32,
    rows: u64,
    epoch: u64,
    src: &impl Source,
    old: Option<&RabitqIndex>,
) -> Result<BuildReport> {
    let mut v = vec![0.0f32; dim as usize];
    let keep = old.filter(|o| {
        rows / 4 < o.head.trained
            && (o.frame.center().is_none()
                || (o.rows()..rows).all(|id| {
                    load(src, id, &mut v);
                    unit(norm2(&v))
                }))
    });
    let (center, trained) = match keep {
        Some(o) => (
            o.frame.center().map_or(vec![0.0; dim as usize], <[f32]>::to_vec),
            o.head.trained,
        ),
        None => (train(src, dim as usize, rows), rows),
    };
    let head = Head {
        dim,
        rows,
        epoch,
        trained,
    };
    let mut enc = Encoder::new(Frame::centered(Rotation::standard(dim)?, &center)?);
    let mut report = BuildReport {
        rows,
        ..BuildReport::default()
    };
    let mut table = Vec::with_capacity(head.segments());
    let tmp = path.with_extension("rbq.tmp");
    // Neu anlegen statt leeren: einem Link unter diesem Namen darf niemand folgen.
    match std::fs::remove_file(&tmp) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
        _ => {}
    }
    let mut out = BufWriter::new(File::create_new(&tmp)?);
    out.write_all(&vec![0u8; head.data_at()])?;

    let mut code = vec![0u8; rabitq::code_dim(dim) as usize / 8];
    let mut buf = Vec::new();
    for s in 0..head.segments() {
        let n = head.seg_rows(s);
        let first = (s * SEG_ROWS) as u64;
        // Nur ein Segment mit gleicher Zeilenzahl ist dasselbe Segment.
        let prev = old.filter(|o| s < o.segments() && o.seg_rows(s) == n);
        if let Some(o) = prev.filter(|o| keep.is_some() && o.check(s)) {
            out.write_all(o.raw(s))?;
            table.push(o.crcs(s));
            report.reused += 1;
            continue;
        }
        let mut source = source_crc(src, first, n);
        if let Some(o) = prev {
            if o.crcs(s).1 != source {
                source = o.crcs(s).1;
                report.source_damaged.push(s);
            }
        }
        buf.clear();
        buf.resize(n.div_ceil(BLOCK) * head.block(), 0);
        for i in 0..n {
            load(src, first + i as u64, &mut v);
            let f = enc.encode(&v, &mut code)?;
            let at = i / BLOCK * head.block();
            put_row(&mut buf[at..at + head.block()], i % BLOCK, &code, f);
        }
        out.write_all(&buf)?;
        table.push((crc32(&buf), source));
        report.encoded += 1;
    }
    out.seek(SeekFrom::Start(0))?;
    out.write_all(&head.encode(&table, &center))?;
    let file = out.into_inner().map_err(|e| StoreError::Io(e.into_error()))?;
    file.sync_all()?;
    std::fs::rename(&tmp, path)?;
    if let Some(dir) = path.parent() {
        File::open(dir)?.sync_all()?;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hostile_headers_are_errors_not_panics() {
        let h = Head {
            dim: 16,
            rows: 0,
            epoch: 0,
            trained: 0,
        };
        let good = h.encode(&[], &[0.5; 16]);
        assert_eq!(Head::decode(&good).unwrap(), h);
        for bit in 0..good.len() * 8 {
            let mut b = good.clone();
            b[bit / 8] ^= 1 << (bit % 8);
            assert!(Head::decode(&b).is_err(), "Bit {bit}");
        }
        for cut in 0..good.len() {
            assert!(Head::decode(&good[..cut]).is_err());
        }
        // Riesige Zeilenzahl mit gültiger Kennung darf die Rechnung nicht überlaufen lassen.
        let mut b = good;
        put_u64(&mut b, 32, u64::MAX);
        assert!(Head::decode(&b).is_err());
    }
}
