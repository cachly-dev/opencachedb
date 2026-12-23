//! Gemeinsames WAL aller Mandanten.
//!
//! ```text
//! <ziel>/.wal/LOCK                ein Schreiber je Ziel
//!             <nr, 16 hex>.wal    Segmente, aufsteigend; das höchste ist aktiv
//!             durable             bis wohin fsync zurück ist: nr u64 | position u64 | crc u32
//! Segment:    "OCDBWAL3" | nr u64 | spalten_len u32 | crc u32 | Spalten | Nullen bis 64
//! Rahmen:     magic u32 | crc(Byte 8..32) u32 | nr u64 | payload_len u32 | zeilen u32
//!             | mandant_len u16 | art u8 | 0 u8 | crc(Rest) u32 | Mandant, auf 8 aufgefüllt | payload
//! ```
//!
//! `crc` ist CRC32C (Castagnoli). `Spalten` ist [`columns::LAYOUT`], `payload` sind die Puffer der Spalten in der
//! Form aus [`mod@columns`]; seine Länge ist ein Vielfaches von 8, so liegt in der Datei jeder Puffer ausgerichtet.
//! Alles little-endian. Der Punkt im Namen `.wal` ist Absicht: so kann kein [`crate::TenantId`] heißen.
//!
//! Ältere Segmente werden beim Öffnen noch gelesen, aber nie mehr geschrieben: in `OCDBWAL2` und `OCDBWAL1` steht
//! statt `Spalten` ein Arrow-Schema und als `payload` eine Arrow-IPC-Nachricht, in `OCDBWAL1` sind die Prüfsummen
//! CRC-32/IEEE.
//!
//! **Segmente werden wiederverwendet.** Überschreiben synct schneller als Anhängen, weil sich keine
//! Dateilänge ändert. Alte Rahmen hinter dem Ende erkennt jeder Leser an der falschen Nummer.
//!
//! **Nach einem Absturz.** Bis zur Marke `durable` ist jedes Byte bestätigt: passt dort eine Prüfsumme
//! nicht, bricht das Öffnen mit [`IngestError::Corrupt`] ab. Dahinter steht höchstens ein Paket, für das
//! niemand eine Quittung hat; ist es beschädigt, wird es abgeschnitten und in [`Recovery`] gemeldet.
//!
//! Andere Prozesse lesen mit (`tools/opencachedb/opencachedb/hot.py`). Sie dürfen nur bis `durable`.

use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, IoSlice, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use arrow_array::RecordBatch;
use arrow_buffer::{Buffer, MutableBuffer};
use arrow_ipc::reader::StreamDecoder;

use crate::columns;
use crate::files::{self, regular};
use crate::table::SCHEMA;
use crate::{IngestError, Result, TenantId};

pub const WAL_DIR: &str = ".wal";
const SEGMENT_MAGIC: &[u8; 8] = b"OCDBWAL3";
const SEGMENT_MAGIC_V2: &[u8; 8] = b"OCDBWAL2";
const SEGMENT_MAGIC_V1: &[u8; 8] = b"OCDBWAL1";
const FRAME_MAGIC: u32 = 0x4644_434F; // "OCDF"
const HEAD: usize = 32;
/// Höhere Segmentnummern vergibt der Schreiber nie; dahinter liefe das Hochzählen über.
const MAX_NR: u64 = u64::MAX / 2;

/// Prüfsumme eines Segments; folgt aus seiner Kennung.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sum {
    /// CRC-32/IEEE, nur in Segmenten der Fassung 1.
    Ieee,
    Crc32c,
}

impl Sum {
    /// Rechnet `b` an die Prüfsumme `crc` an; 0 ist der Anfang.
    fn add(self, crc: u32, b: &[u8]) -> u32 {
        match self {
            Sum::Crc32c => crc32c::crc32c_append(crc, b),
            Sum::Ieee => {
                let mut h = crc32fast::Hasher::new_with_initial(crc);
                h.update(b);
                h.finalize()
            }
        }
    }
    fn of(self, b: &[u8]) -> u32 {
        self.add(0, b)
    }
}

/// Was beim Öffnen abgeschnitten wurde: der beschädigte, nie bestätigte Rest hinter dem letzten Rahmen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Recovery {
    /// WAL-Segment, das gekürzt wurde.
    pub segment: u64,
    /// Bis hierher (Byte) war es heil und ist es erhalten.
    pub kept: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Kind {
    Rows = 1,
    /// Alles, was vorher von diesem Mandanten kam, gilt nicht mehr.
    Erase = 2,
    /// Das Segment ist ordentlich abgeschlossen.
    End = 3,
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().expect("vier Bytes"))
}
fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().expect("acht Bytes"))
}

pub(crate) fn sync_dir(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}

/// Fertiger Rahmen bis auf die Segmentnummer. `body` teilt sich den Speicher mit den Spalten.
pub(crate) struct Frame {
    head: Vec<u8>,
    body: Vec<Buffer>,
}

impl Frame {
    pub fn new(kind: Kind, tenant: &str, rows: usize, body: Vec<Buffer>) -> Frame {
        Frame::with(Sum::Crc32c, kind, tenant, rows, body)
    }

    fn with(sum: Sum, kind: Kind, tenant: &str, rows: usize, body: Vec<Buffer>) -> Frame {
        let mut head = vec![0u8; HEAD + tenant.len().next_multiple_of(8)];
        head[HEAD..HEAD + tenant.len()].copy_from_slice(tenant.as_bytes());
        let len: usize = body.iter().map(Buffer::len).sum();
        let crc = body.iter().fold(sum.of(&head[HEAD..]), |crc, b| sum.add(crc, b));
        head[0..4].copy_from_slice(&FRAME_MAGIC.to_le_bytes());
        head[16..20].copy_from_slice(&(len as u32).to_le_bytes());
        head[20..24].copy_from_slice(&(rows as u32).to_le_bytes());
        head[24..26].copy_from_slice(&(tenant.len() as u16).to_le_bytes());
        head[26] = kind as u8;
        head[28..32].copy_from_slice(&crc.to_le_bytes());
        Frame { head, body }
    }

    pub fn len(&self) -> u64 {
        (self.head.len() + self.body.iter().map(Buffer::len).sum::<usize>()) as u64
    }

    fn seal(&mut self, sum: Sum, nr: u64) {
        self.head[8..16].copy_from_slice(&nr.to_le_bytes());
        let crc = sum.of(&self.head[8..HEAD]);
        self.head[4..8].copy_from_slice(&crc.to_le_bytes());
    }
}

/// Bis wohin andere Prozesse lesen dürfen.
#[derive(Debug)]
struct Durable(File);

impl Durable {
    fn publish(&self, nr: u64, pos: u64) -> io::Result<()> {
        let mut b = [0u8; 20];
        b[..8].copy_from_slice(&nr.to_le_bytes());
        b[8..16].copy_from_slice(&pos.to_le_bytes());
        let crc = Sum::Crc32c.of(&b[..16]);
        b[16..].copy_from_slice(&crc.to_le_bytes());
        // Ohne fsync: nach einem Stromausfall darf die Marke zu alt sein, aber nie zu neu.
        self.0.write_all_at(&b, 0)
    }

    /// `Ok(None)`: noch keine Marke (leer, zu kurz oder nur Nullen, z. B. nach einem Stromausfall vor dem
    /// ersten Zurückschreiben). `Err(())`: eine Marke, deren Prüfsumme nicht passt.
    #[allow(clippy::type_complexity)]
    fn read(&self) -> io::Result<std::result::Result<Option<(u64, u64)>, ()>> {
        let mut b = [0u8; 20];
        let n = self.0.read_at(&mut b, 0)?;
        if n < b.len() || b == [0; 20] {
            return Ok(Ok(None));
        }
        // Die Marke trägt keine Fassung; vor einer Umstellung geschriebene haben noch CRC-32/IEEE.
        let good = [Sum::Crc32c, Sum::Ieee]
            .iter()
            .any(|s| s.of(&b[..16]) == u32_at(&b, 16));
        Ok(good.then(|| Some((u64_at(&b, 0), u64_at(&b, 8)))).ok_or(()))
    }
}

/// Ein aus dem WAL gelesenes Paket.
#[derive(Debug)]
pub(crate) struct Replayed {
    pub kind: Kind,
    pub tenant: TenantId,
    pub batch: RecordBatch,
}

/// Bekommt den Fehler; `true` heißt noch einmal versuchen.
pub(crate) type Again<'a> = &'a dyn Fn(&io::Error) -> bool;

/// Abgelegtes Segment, das überschrieben werden darf.
#[derive(Debug)]
pub(crate) struct Spare {
    pub path: PathBuf,
    /// Höchste Segmentnummer, deren Bytes noch darin stehen können.
    pub held: u64,
}

/// Der schreibende Teil. Gehört genau einem Thread.
#[derive(Debug)]
pub(crate) struct Wal {
    dir: PathBuf,
    size: u64,
    durable: Durable,
    file: File,
    pub nr: u64,
    pub pos: u64,
    start: u64,
    _lock: File,
}

fn numbered(dir: &Path) -> Result<BTreeSet<u64>> {
    let mut out = BTreeSet::new();
    for e in fs::read_dir(dir)? {
        let name = e?.file_name();
        let nr = name.to_str().and_then(|n| n.strip_suffix(".wal"));
        out.extend(
            nr.filter(|n| n.len() == 16)
                .and_then(|n| u64::from_str_radix(n, 16).ok()),
        );
    }
    Ok(out)
}

pub(crate) fn segment_path(dir: &Path, nr: u64) -> PathBuf {
    dir.join(format!("{nr:016x}.wal"))
}

/// Belegt eine Datei mit Nullen, damit spätere fsyncs nur noch Daten schreiben.
pub(crate) fn allocate(dir: &Path, name: &str, size: u64) -> io::Result<PathBuf> {
    let path = dir.join(name);
    let mut f = files::create(&path)?;
    match io::copy(&mut io::repeat(0).take(size), &mut f).and_then(|_| f.sync_all()) {
        Ok(()) => Ok(path),
        Err(e) => {
            let _ = fs::remove_file(&path); // Halb belegt nähme es einer vollen Platte den letzten Platz.
            Err(e)
        }
    }
}

/// Segmentnummer und Pakete, aufsteigend.
pub(crate) type Replay = Vec<(u64, Vec<Replayed>)>;

/// Öffnet eine Datei mit festem Namen, ohne sie zu leeren. Fehlt sie, wird sie angelegt.
fn fixed(path: &Path) -> Result<File> {
    let mut open = OpenOptions::new();
    open.read(true).write(true);
    match open.clone().create_new(true).open(path) {
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
        r => return Ok(r?),
    }
    regular(path)?;
    Ok(open.open(path)?)
}

/// Ein Schreiber je Ziel. Die Sperre fällt, wenn der Prozess endet, auch bei `kill -9`.
pub(crate) fn lock(root: &Path) -> Result<File> {
    let dir = root.join(WAL_DIR);
    match fs::create_dir(&dir) {
        Err(e) if e.kind() != io::ErrorKind::AlreadyExists => return Err(e.into()),
        _ => {}
    }
    if !fs::symlink_metadata(&dir)?.is_dir() {
        return Err(IngestError::Symlink(dir));
    }
    let lock = fixed(&dir.join("LOCK"))?;
    lock.try_lock().map_err(|e| match e {
        fs::TryLockError::WouldBlock => IngestError::Locked,
        fs::TryLockError::Error(e) => e.into(),
    })?;
    Ok(lock)
}

impl Wal {
    /// Spielt vorhandene Segmente ab und beginnt ein neues. `floor`: höchste Segmentnummer, die schon
    /// in einer Parquet-Datei steht.
    pub fn open(root: &Path, lock: File, size: u64, floor: u64) -> Result<(Wal, Replay, Option<Recovery>)> {
        let dir = root.join(WAL_DIR);
        for e in fs::read_dir(&dir)? {
            let p = e?.path();
            if p.extension().is_some_and(|x| x == "spare") {
                fs::remove_file(p)?;
            }
        }
        let durable = Durable(fixed(&dir.join("durable"))?);
        // Ohne lesbare Marke ließe sich ein Schaden an Bestätigtem nicht von einem Absturzrest
        // unterscheiden: lieber anhalten als still weniger liefern.
        let known = durable
            .read()?
            .map_err(|()| IngestError::Corrupt(dir.join("durable")))?;
        let numbers = numbered(&dir)?;
        let last = numbers.last().copied();
        // Segmente gehen der Reihe nach, und die Marke steht nie auf einem, das es noch nicht gibt. Eine Lücke
        // oder ein fehlendes Ende ist also kein Absturzrest.
        let gap = numbers.iter().zip(numbers.iter().skip(1)).find(|(a, b)| *a + 1 != **b);
        let missing = gap.map(|(a, _)| a + 1);
        let missing = missing.or(known.map(|(n, _)| n).filter(|n| last.is_none_or(|l| l < *n)));
        if let Some(nr) = missing {
            return Err(IngestError::Corrupt(segment_path(&dir, nr)));
        }
        let mut old = Vec::with_capacity(numbers.len());
        let mut cut = None;
        for nr in numbers {
            let path = segment_path(&dir, nr);
            let r = replay(&path, nr)?;
            // Bestätigte Daten dürfen nicht still fehlen: ein mittleres Segment braucht sein
            // Ende, das letzte muss mindestens bis zur Marke reichen.
            let short = known.is_some_and(|(n, pos)| n == nr && r.end < pos);
            if short || (!r.ended && Some(nr) != last) {
                return Err(IngestError::Corrupt(path));
            }
            if !r.ended {
                close_torn(&path, r.sum, nr, r.end)?;
                cut = r.torn.then_some(Recovery {
                    segment: nr,
                    kept: r.end,
                });
            }
            old.push((nr, r.frames));
        }
        let nr = last.unwrap_or(0).max(floor);
        if nr > MAX_NR {
            return Err(IngestError::Corrupt(segment_path(&dir, nr)));
        }
        let nr = nr + 1;
        let (file, start) = begin(&dir, nr, &allocate(&dir, "next.spare", size)?)?;
        durable.publish(nr, start)?;
        sync_dir(root)?;
        let wal = Wal {
            dir,
            size,
            durable,
            file,
            nr,
            pos: start,
            start,
            _lock: lock,
        };
        Ok((wal, old, cut))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }
    pub fn is_empty(&self) -> bool {
        self.pos == self.start
    }
    pub fn full(&self) -> bool {
        self.pos >= self.size
    }

    /// Schreibt alle Rahmen mit einem fsync und gibt sie danach für andere Prozesse frei. Ist die Platte voll,
    /// entscheidet `again`, ob es dieselbe Stelle noch einmal versucht: vor dem fsync ist nichts entschieden.
    pub fn commit(&mut self, frames: &mut [Frame], again: Again) -> io::Result<()> {
        frames.iter_mut().for_each(|f| f.seal(Sum::Crc32c, self.nr));
        while let Err(e) = self.write(frames) {
            let full = matches!(e.kind(), io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded);
            if !full || !again(&e) {
                return Err(e);
            }
        }
        self.file.sync_data()?;
        self.pos += frames.iter().map(Frame::len).sum::<u64>();
        self.durable.publish(self.nr, self.pos)
    }

    /// Schreibt ab dem Ende des letzten bestätigten Rahmens; Reste eines Fehlversuchs werden überschrieben.
    fn write(&mut self, frames: &[Frame]) -> io::Result<()> {
        self.file.seek(SeekFrom::Start(self.pos))?;
        let mut parts: Vec<IoSlice> = Vec::new();
        for f in frames.iter() {
            parts.push(IoSlice::new(&f.head));
            parts.extend(f.body.iter().map(|b| IoSlice::new(b)));
        }
        let mut rest = parts.as_mut_slice();
        while !rest.is_empty() {
            match self.file.write_vectored(rest) {
                Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
                Ok(n) => IoSlice::advance_slices(&mut rest, n),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// Schließt das Segment ab und beginnt das nächste. Gibt die Nummer des alten zurück.
    pub fn rotate(&mut self, next: PathBuf, again: Again) -> Result<u64> {
        self.commit(&mut [Frame::new(Kind::End, "", 0, Vec::new())], again)?;
        let old = self.nr;
        let (file, start) = begin(&self.dir, old + 1, &next)?;
        (self.file, self.start, self.pos, self.nr) = (file, start, start, old + 1);
        self.durable.publish(self.nr, self.pos)?;
        Ok(old)
    }
}

/// Macht aus der belegten Datei `path` Segment `nr`. Unter seinem Namen ist es erst sichtbar, wenn der Kopf steht.
fn begin(dir: &Path, nr: u64, path: &Path) -> Result<(File, u64)> {
    let mut head = Vec::with_capacity(256);
    head.extend_from_slice(SEGMENT_MAGIC);
    head.extend_from_slice(&nr.to_le_bytes());
    head.extend_from_slice(&(columns::LAYOUT.len() as u32).to_le_bytes());
    let crc = Sum::Crc32c.add(Sum::Crc32c.of(&head[8..]), columns::LAYOUT);
    head.extend_from_slice(&crc.to_le_bytes());
    head.extend_from_slice(columns::LAYOUT);
    head.resize(head.len().next_multiple_of(64), 0);
    regular(path)?;
    let mut file = OpenOptions::new().write(true).open(path)?;
    file.write_all(&head)?;
    file.sync_data()?;
    fs::rename(path, segment_path(dir, nr))?;
    sync_dir(dir)?;
    Ok((file, head.len() as u64))
}

/// Schneidet einen halben Rahmen am Ende ab und schließt das Segment ab.
fn close_torn(path: &Path, sum: Sum, nr: u64, end: u64) -> Result<()> {
    let mut f = OpenOptions::new().write(true).open(path)?;
    f.set_len(end)?;
    f.seek(SeekFrom::Start(end))?;
    let mut last = Frame::with(sum, Kind::End, "", 0, Vec::new());
    last.seal(sum, nr);
    f.write_all(&last.head)?;
    f.sync_all()?;
    Ok(())
}

struct Segment {
    frames: Vec<Replayed>,
    end: u64,
    ended: bool,
    sum: Sum,
    /// Hinter `end` beginnt ein Rahmen dieses Segments, der nicht heil ist.
    torn: bool,
}

/// Gehört ein nicht passender Kopf zu diesem Segment (abgerissen oder beschädigt), oder ist er nur ein
/// Rest aus der früheren Verwendung der Datei? Von Kennung und Nummer überlebt ein einzelnes falsches
/// Bit immer eine; ein alter Rahmen hat eine andere Nummer und eine passende Kopf-Prüfsumme.
fn is_torn(sum: Sum, h: &[u8], nr: u64) -> bool {
    let (magic, mine) = (u32_at(h, 0) == FRAME_MAGIC, u64_at(h, 8) == nr);
    mine || (magic && u32_at(h, 4) != sum.of(&h[8..HEAD]))
}

/// Eine ganze Datei, im Speicher ausgerichtet: die Spalten darin werden ohne Kopie benutzt.
fn load(path: &Path) -> io::Result<Buffer> {
    let mut f = File::open(path)?;
    let mut all = MutableBuffer::from_len_zeroed(f.metadata()?.len() as usize);
    f.read_exact(all.as_slice_mut())?;
    Ok(all.into())
}

/// Liest ein Segment bis zum ersten Rahmen, der nicht dazugehört oder nicht ganz ist.
fn replay(path: &Path, nr: u64) -> Result<Segment> {
    regular(path)?;
    let all = load(path)?;
    let corrupt = || IngestError::Corrupt(path.to_owned());
    // `begin` benennt erst nach dem fsync um: ein kaputter Kopf ist nie ein normaler Absturz.
    if all.len() < 24 || u64_at(&all, 8) != nr {
        return Err(corrupt());
    }
    let (sum, arrow) = match &all[..8] {
        m if m == SEGMENT_MAGIC => (Sum::Crc32c, false),
        m if m == SEGMENT_MAGIC_V2 => (Sum::Crc32c, true),
        m if m == SEGMENT_MAGIC_V1 => (Sum::Ieee, true),
        _ => return Err(corrupt()),
    };
    let schema_end = 24 + u32_at(&all, 16) as usize;
    let schema = all.get(24..schema_end).ok_or_else(corrupt)?;
    if sum.add(sum.of(&all[8..20]), schema) != u32_at(&all, 20) {
        return Err(corrupt());
    }
    let mut decoder = StreamDecoder::new();
    let known = if arrow {
        decoder.decode(&mut all.slice_with_length(24, schema_end - 24))?;
        decoder.schema().is_some_and(|s| s.fields() == SCHEMA.fields())
    } else {
        schema == columns::LAYOUT
    };
    if !known {
        return Err(corrupt());
    }
    let mut out = Segment {
        frames: Vec::new(),
        end: schema_end.next_multiple_of(64) as u64,
        ended: false,
        sum,
        torn: false,
    };
    loop {
        let at = out.end as usize;
        let Some(h) = all.get(at..at + HEAD) else {
            return Ok(out);
        };
        if u32_at(h, 0) != FRAME_MAGIC || u32_at(h, 4) != sum.of(&h[8..]) || u64_at(h, 8) != nr {
            out.torn = is_torn(sum, h, nr);
            return Ok(out);
        }
        let name_len = usize::from(u16::from_le_bytes([h[24], h[25]]));
        let payload = at + HEAD + name_len.next_multiple_of(8);
        let len = u32_at(h, 16) as usize;
        // Ab hier gehört der Rahmen sicher zu diesem Segment.
        let Some(rest) = all.get(at + HEAD..payload + len) else {
            out.torn = true;
            return Ok(out);
        };
        if sum.of(rest) != u32_at(h, 28) {
            out.torn = true;
            return Ok(out);
        }
        out.end = (payload + len) as u64;
        // Ab hier stimmt die Prüfsumme: Unverständliches ist ein Fehler, kein Absturzrest.
        if !arrow && !len.is_multiple_of(8) {
            return Err(corrupt());
        }
        let kind = match h[26] {
            1 => Kind::Rows,
            2 => Kind::Erase,
            3 => {
                out.ended = true;
                return Ok(out);
            }
            _ => return Err(corrupt()),
        };
        let name = std::str::from_utf8(&rest[..name_len]).map_err(|_| corrupt())?;
        let batch = match kind {
            Kind::Rows if !arrow => {
                let rows = u32_at(h, 20) as usize;
                columns::decode(&all.slice_with_length(payload, len), rows).ok_or_else(corrupt)?
            }
            Kind::Rows => decoder
                .decode(&mut all.slice_with_length(payload, len))?
                .ok_or_else(corrupt)?,
            _ => RecordBatch::new_empty(SCHEMA.clone()),
        };
        out.frames.push(Replayed {
            kind,
            tenant: TenantId::new(name)?,
            batch,
        });
    }
}

#[cfg(test)]
mod fuzz;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table;
    use crate::{EventKind, UsageEvent};
    use arrow_ipc::writer::{StreamEncoder, StreamWriter};
    use std::cell::Cell;

    struct Dir(PathBuf);

    impl Dir {
        fn new(name: &str) -> Dir {
            let p = std::env::temp_dir().join(format!("ocdb-wal-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            Dir(p)
        }
        fn open(&self) -> Result<(Wal, Replay, Option<Recovery>)> {
            Wal::open(&self.0, lock(&self.0)?, 16 << 10, 0)
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn rows(ts_ms: i64) -> RecordBatch {
        let e = UsageEvent {
            ts_ms,
            event: EventKind::Query,
            query_hash: Some("q".into()),
            hit: Some(true),
            latency_us: None,
            cost_tokens: None,
            lesson_row_id: None,
            injected_tokens: None,
            prevented_tokens: None,
            prevented_error: None,
        };
        table::batch(&[e]).unwrap()
    }

    fn frame(tenant: &str, ts_ms: i64) -> Frame {
        Frame::new(Kind::Rows, tenant, 1, columns::encode(&rows(ts_ms)).unwrap())
    }

    /// Ein Segment, wie es ältere Fassungen geschrieben haben: Arrow-Schema im Kopf, Arrow-IPC in den Rahmen.
    pub(super) fn arrow_segment(magic: &[u8; 8], sum: Sum, nr: u64, frames: &[(&str, RecordBatch)]) -> Vec<u8> {
        let mut w = StreamWriter::try_new(Vec::new(), &SCHEMA).unwrap();
        w.flush().unwrap();
        let schema = w.get_ref().clone();
        let mut out = magic.to_vec();
        out.extend_from_slice(&nr.to_le_bytes());
        out.extend_from_slice(&(schema.len() as u32).to_le_bytes());
        out.extend_from_slice(&sum.add(sum.of(&out[8..]), &schema).to_le_bytes());
        out.extend_from_slice(&schema);
        out.resize(out.len().next_multiple_of(64), 0);
        let mut e = StreamEncoder::try_new(&SCHEMA).unwrap();
        e.encode(&RecordBatch::new_empty(SCHEMA.clone())).unwrap();
        for (tenant, rows) in frames {
            let mut f = Frame::with(sum, Kind::Rows, tenant, rows.num_rows(), e.encode(rows).unwrap());
            f.seal(sum, nr);
            out.extend_from_slice(&f.head);
            f.body.iter().for_each(|b| out.extend_from_slice(b));
        }
        out
    }

    /// Kippt ein Bit an Ort und Stelle; zweimal gekippt ist wie nie.
    fn flip(f: &File, bit: u64) {
        let mut b = [0u8];
        f.read_exact_at(&mut b, bit / 8).unwrap();
        f.write_all_at(&[b[0] ^ 1 << (bit % 8)], bit / 8).unwrap();
    }

    #[test]
    fn new_checksums_are_castagnoli() {
        // Prüfwert aus RFC 3720 bzw. dem Katalog der CRC-Verfahren; IEEE ergäbe 0xCBF43926.
        assert_eq!(Sum::Crc32c.of(b"123456789"), 0xE306_9283);
        assert_eq!(Sum::Crc32c.add(Sum::Crc32c.of(b"1234"), b"56789"), 0xE306_9283);
        assert_eq!(Sum::Ieee.of(b"123456789"), 0xCBF4_3926);
        assert_eq!(Sum::Ieee.add(Sum::Ieee.of(b"1234"), b"56789"), 0xCBF4_3926);
    }

    /// Jedes einzelne Bit: hinter der Marke wird genau das unbestätigte Paket abgeschnitten und gemeldet,
    /// davor endet das Lesen vor der Marke, und das Öffnen bricht deshalb ab.
    #[test]
    fn every_flipped_bit_is_found() {
        let d = Dir::new("bits");
        let (mut wal, ..) = d.open().unwrap();
        let mut frames = [frame("a", 1), frame("b", 2)];
        wal.commit(&mut frames, &|_| false).unwrap();
        let (nr, start, mark) = (wal.nr, wal.start, wal.pos);
        wal.commit(&mut [frame("a", 3)], &|_| false).unwrap();
        let end = wal.pos;
        drop(wal);
        let path = segment_path(&d.0.join(WAL_DIR), nr);
        let clean = replay(&path, nr).unwrap();
        assert_eq!((clean.end, clean.frames.len(), clean.torn), (end, 3, false));
        let f = OpenOptions::new().read(true).write(true).open(&path).unwrap();
        for bit in mark * 8..end * 8 {
            flip(&f, bit);
            let r = replay(&path, nr).unwrap();
            assert_eq!((r.end, r.frames.len(), r.torn), (mark, 2, true), "Bit {bit}");
            flip(&f, bit);
        }
        for bit in start * 8..mark * 8 {
            flip(&f, bit);
            let r = replay(&path, nr).unwrap();
            assert!(r.end < mark && r.torn, "Bit {bit}");
            flip(&f, bit);
        }
        // Der Kopf steht vor dem Umbenennen fest: jeder Schaden darin ist ein Fehler, nie ein Absturzrest.
        for bit in 0..(24 + columns::LAYOUT.len() as u64) * 8 {
            flip(&f, bit);
            assert!(replay(&path, nr).is_err(), "Bit {bit}");
            flip(&f, bit);
        }
    }

    /// Eine Marke mit falscher Prüfsumme hält an, eine fehlende (Stromausfall ganz am Anfang) nicht.
    #[test]
    fn a_damaged_mark_stops_the_open() {
        let d = Dir::new("mark");
        let (mut wal, ..) = d.open().unwrap();
        wal.commit(&mut [frame("a", 1)], &|_| false).unwrap();
        drop(wal);
        let path = d.0.join(WAL_DIR).join("durable");
        let f = OpenOptions::new().read(true).write(true).open(&path).unwrap();
        for bit in 0..160 {
            flip(&f, bit);
            assert!(
                matches!(d.open(), Err(IngestError::Corrupt(p)) if p == path),
                "Bit {bit}"
            );
            flip(&f, bit);
        }
        f.set_len(0).unwrap();
        let (_, old, cut) = d.open().unwrap();
        assert_eq!((old.iter().map(|(_, f)| f.len()).sum::<usize>(), cut), (1, None));
    }

    /// Ein WAL der Fassungen 1 und 2 (Arrow-IPC, in 1 mit CRC-32/IEEE), samt abgerissenem Ende, wird übernommen.
    #[test]
    fn segments_of_older_versions_are_still_read() {
        for (magic, sum) in [(SEGMENT_MAGIC_V1, Sum::Ieee), (SEGMENT_MAGIC_V2, Sum::Crc32c)] {
            let d = Dir::new("old");
            let dir = d.0.join(WAL_DIR);
            fs::create_dir(&dir).unwrap();
            let kept = arrow_segment(magic, sum, 7, &[("a", rows(1))]).len() as u64;
            let mut blob = arrow_segment(magic, sum, 7, &[("a", rows(1)), ("a", rows(2))]);
            *blob.last_mut().unwrap() ^= 1;
            fs::write(segment_path(&dir, 7), &blob).unwrap();
            let mut mark = [7u64.to_le_bytes(), kept.to_le_bytes()].concat();
            mark.extend_from_slice(&sum.of(&mark).to_le_bytes());
            fs::write(dir.join("durable"), mark).unwrap();

            let (wal, old, cut) = d.open().unwrap();
            assert_eq!((old[0].0, old[0].1.len()), (7, 1));
            assert_eq!(old[0].1[0].batch, rows(1));
            assert_eq!(cut, Some(Recovery { segment: 7, kept }));
            drop(wal);
            // Das neue End in der alten Prüfsumme: beim zweiten Öffnen ist das Segment ordentlich zu Ende.
            assert!(replay(&segment_path(&dir, 7), 7).unwrap().ended);
            let (_, old, cut) = d.open().unwrap();
            assert_eq!((old[0].1.len(), cut), (1, None));
        }
    }

    /// Volle Platte beim Schreiben: nichts ist bestätigt, und sobald Platz ist, geht es an derselben Stelle weiter.
    #[test]
    #[cfg(target_os = "linux")]
    fn a_full_disk_is_retried_at_the_same_place() {
        let root = std::env::temp_dir().join(format!("ocdb-full-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let (mut wal, ..) = Wal::open(&root, lock(&root).unwrap(), 4096, 0).unwrap();
        let frame = || [frame("a", 1)];
        wal.commit(&mut frame(), &|_| false).unwrap();
        let (pos, tries) = (wal.pos, Cell::new(0));
        let real = std::mem::replace(&mut wal.file, OpenOptions::new().write(true).open("/dev/full").unwrap());
        let e = wal.commit(&mut frame(), &|_| {
            tries.set(tries.get() + 1);
            tries.get() < 3
        });
        assert_eq!(e.unwrap_err().kind(), io::ErrorKind::StorageFull);
        assert_eq!((tries.get(), wal.pos), (3, pos));
        wal.file = real;
        wal.commit(&mut frame(), &|_| false).unwrap();
        let path = segment_path(wal.dir(), wal.nr);
        assert_eq!(replay(&path, wal.nr).unwrap().frames.len(), 2);
        drop(wal);
        fs::remove_dir_all(&root).unwrap();
    }
}
