//! Der Mandanten-Speicher: Slab (mmap) + redb, mit Schreibprotokoll und Reparatur.
//!
//! # Schreibprotokoll (warum es absturzsicher ist)
//!
//! redb ist die einzige Wahrheit über die Zeilenzahl. Ein Batch läuft so:
//!
//! 1. Kopf des Slabs auf `dirty` setzen (einmal pro Sitzung, vor der ersten Änderung).
//! 2. Neue Zeilen **hinter** die bestätigte Zeilenzahl schreiben, dann `msync` + `fsync`.
//!    Ein Absturz hier hinterlässt nur Zeilen, die niemand zählt.
//! 3. redb-Transaktion: Einträge, Blobs, Verdrängungen, `rows`, `epoch`; `commit`.
//! 4. Erst danach `valid_until` der verdrängten alten Zeilen im Slab nachziehen.
//!    Ein Absturz zwischen 3 und 4 ist sicher, weil der Kopf noch `dirty` ist:
//!    beim nächsten Öffnen schreibt die Reparatur alle Zeitspalten aus redb neu.
//!
//! Sauberes Schließen schreibt `clean` + Zeilenzahl + Epoche in den Kopf. Nur
//! wenn Kopf `clean` ist und Zeilenzahl und Epoche mit redb übereinstimmen,
//! entfällt die Reparatur (schneller Kaltstart).

use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use redb::{Database, Durability, ReadableDatabase, ReadableMultimapTable, ReadableTable, ReadableTableMetadata};
use sha2::{Digest, Sha256};

use crate::error::{Result, StoreError};
use crate::kernels::{self, BLOCK};
use crate::meta::{
    EntryRecord, BLOBS, BLOB_REFS, CURRENT, ENTRIES, ENTRY_KEY, HISTORY, K_CHUNK_ROWS, K_DIM, K_EPOCH, K_ROWS, NONE,
    STATE,
};
use crate::quant::{self, Query};
use crate::rabitq::{split_block, Frame, RabitqQuery, Rotation};
use crate::rabitq_index::{self, BuildReport, RabitqIndex, Source, SEG_ROWS};
use crate::slab::{get_i64, get_u32, Geometry, Header, Slab, OPEN, STATE_CLEAN, STATE_DIRTY};
use crate::snapshot::StoreSnapshot;
use crate::topk::{Hit, TopK};

/// Dateiname der Slab-Datei im Mandantenverzeichnis.
pub const SLAB_FILE: &str = "vectors.slab";
/// Dateiname der redb-Datenbank im Mandantenverzeichnis.
pub const META_FILE: &str = "meta.redb";
/// Dateiname des abgeleiteten RaBitQ-Index im Mandantenverzeichnis.
pub const RABITQ_FILE: &str = "vectors.rbq";

/// Einstellungen beim Öffnen.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Vektordimension (muss beim Wiederöffnen gleich sein).
    pub dim: u32,
    /// Zeilen pro Chunk; nur beim Anlegen wirksam, danach gilt der Wert im Kopf.
    pub chunk_rows: u32,
    /// Obergrenze für den Nutzer-Cache von redb (Heap!). redb liest per `pread`,
    /// die Seiten liegen also ohnehin im Seitencache des Betriebssystems; ein
    /// großer redb-Cache hielte sie ein zweites Mal im Heap. Gemessen
    /// (tests/heap.rs, 2 000 Einträge): 1 MiB Cache -> 1,1 MB Heap nach dem
    /// Öffnen, 64 KiB -> 0,13 MB, 0 -> 0,07 MB.
    pub cache_bytes: usize,
    /// `true`: jeder Batch ist nach `apply` auf dem Datenträger (fsync).
    pub durable: bool,
}

impl Options {
    /// Vorgaben: 4096 Zeilen pro Chunk, 64 KiB redb-Cache, dauerhaft.
    pub fn new(dim: u32) -> Options {
        Options {
            dim,
            chunk_rows: 4096,
            cache_bytes: 64 << 10,
            durable: true,
        }
    }
}

/// Welche Zeilen eine Suche betrachtet. Ausgewertet direkt auf den Zeitspalten im Slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    /// Alle Fassungen, auch verdrängte.
    All,
    /// Nur Fassungen mit offenem `valid_until`.
    Current,
    /// Fassungen mit `valid_from <= t < valid_until`.
    ValidAt(i64),
}

impl Filter {
    #[inline]
    fn admits(self, from: i64, until: i64) -> bool {
        match self {
            Filter::All => true,
            Filter::Current => until == OPEN,
            Filter::ValidAt(t) => from <= t && t < until,
        }
    }
}

/// Ein Eintrag mit seinen bi-temporalen Metadaten.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// Eintrags-ID = Zeile im Slab.
    pub id: u64,
    pub key: String,
    /// Gültigkeitszeit, inklusiv.
    pub valid_from: i64,
    /// Gültigkeitszeit, exklusiv; [`OPEN`] = noch gültig.
    pub valid_until: i64,
    /// Transaktionszeit (vom Aufrufer gesetzt; der Speicher liest keine Uhr).
    pub recorded_at: i64,
    /// Die Fassung, die diese verdrängt hat.
    pub superseded_by: Option<u64>,
    /// SHA-256 der Nutzlast (Inhaltsadresse).
    pub content_hash: [u8; 32],
    pub payload_len: u32,
}

/// Eine Schreiboperation.
#[derive(Clone, Debug)]
enum Op {
    Put {
        key: String,
        payload: Vec<u8>,
        vector: Vec<f32>,
        valid_from: i64,
        recorded_at: i64,
    },
    Retract {
        key: String,
        at: i64,
    },
}

/// Mehrere Operationen, die gemeinsam (atomar) übernommen werden.
#[derive(Clone, Debug, Default)]
pub struct WriteBatch {
    ops: Vec<Op>,
}

impl WriteBatch {
    pub fn new() -> WriteBatch {
        WriteBatch::default()
    }

    /// Neue Fassung für `key`. Eine vorhandene offene Fassung wird verdrängt:
    /// ihr `valid_until` wird `valid_from` (höchstens auf ihr eigenes
    /// `valid_from` zurück), `superseded_by` zeigt auf die neue.
    pub fn put(&mut self, key: &str, payload: &[u8], vector: &[f32], valid_from: i64, recorded_at: i64) -> &mut Self {
        self.ops.push(Op::Put {
            key: key.to_owned(),
            payload: payload.to_vec(),
            vector: vector.to_vec(),
            valid_from,
            recorded_at,
        });
        self
    }

    /// Beendet die Gültigkeit der offenen Fassung von `key` zum Zeitpunkt `at`.
    pub fn retract(&mut self, key: &str, at: i64) -> &mut Self {
        self.ops.push(Op::Retract {
            key: key.to_owned(),
            at,
        });
        self
    }

    pub fn len(&self) -> usize {
        self.ops.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }
}

/// Gemessene Dauer der Teilschritte des letzten Öffnens.
#[derive(Clone, Copy, Debug, Default)]
pub struct OpenTimings {
    /// Datei öffnen, sperren, mmap, Kopf prüfen.
    pub slab: Duration,
    /// redb öffnen und Zustand lesen.
    pub meta: Duration,
    /// Reparatur der Zeitspalten (nur nach unsauberem Ende).
    pub repair: Option<Duration>,
    pub total: Duration,
}

/// Zahlen für Berichte.
#[derive(Clone, Copy, Debug)]
pub struct Stats {
    pub rows: u64,
    pub blobs: u64,
    /// Summe der abgelegten Blobs (Kennbyte + Zstd-Rahmen oder Klartext), ohne redb-Verwaltung.
    pub blob_bytes: u64,
    pub slab_bytes: u64,
    pub meta_bytes: u64,
}

/// Ergebnis von [`Store::verify`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyReport {
    pub entries: u64,
    pub blobs: u64,
    pub current_keys: u64,
}

/// Einstellungen von [`Store::search_rabitq`].
#[derive(Clone, Copy, Debug)]
pub struct RabitqParams {
    /// Breite der oberen Schranke in Standardabweichungen des Schätzers. Eine Zeile
    /// fällt weg, wenn ihre Schranke unter dem k-ten verfeinerten Treffer liegt.
    pub eps: f32,
    /// Höchstzahl verfeinerter Kandidaten; begrenzt Latenz und berührte int8-Seiten.
    pub max_refine: usize,
}

impl Default for RabitqParams {
    fn default() -> RabitqParams {
        RabitqParams {
            eps: 3.0,
            max_refine: 2048,
        }
    }
}

/// Die Kandidaten liegen verstreut im Slab: so viele Zeilen voraus wird geladen.
const PREFETCH_AHEAD: usize = 12;

/// Wiederverwendbare Puffer der RaBitQ-Suche (2 Byte je Zeile + Kandidatenliste).
#[derive(Clone, Debug)]
pub struct RabitqScratch {
    acc: Vec<u16>,
    cand: Vec<Hit>,
    seeds: TopK,
}

impl Default for RabitqScratch {
    fn default() -> RabitqScratch {
        RabitqScratch {
            acc: Vec::new(),
            cand: Vec::new(),
            seeds: TopK::new(1),
        }
    }
}

/// Was eine RaBitQ-Suche getan hat.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RabitqStats {
    /// Über den 1-Bit-Index bewertete Zeilen.
    pub coded_rows: u64,
    /// Zeilen ohne (brauchbaren) Index, vollständig mit int8 bewertet.
    pub int8_rows: u64,
    /// Verfeinerte Kandidaten (int8-Zeile gelesen).
    pub refined: u64,
    /// Segmente mit falscher Prüfsumme, die auf int8 zurückgefallen sind.
    pub bad_segments: u64,
    /// `max_refine` hat Kandidaten abgeschnitten, die die Schranke noch zuließ.
    pub truncated: bool,
}

/// Ergebnis von [`Store::scrub`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ScrubReport {
    pub segments: usize,
    /// Zeilen hinter dem Index (dafür gibt es keine Prüfsumme der Quelle).
    pub uncovered_rows: u64,
    /// Beschädigte Segmente in `vectors.rbq`; [`Store::build_rabitq`] heilt sie.
    pub bad_codes: Vec<usize>,
    /// Segmente, deren int8-Quelle im Slab verändert ist. Lokal nicht heilbar:
    /// die Vektoren müssen aus den Nutzlasten neu eingebettet werden.
    pub bad_source: Vec<usize>,
}

/// Nur für Absturztests: wo [`Store::apply_and_crash`] abbricht.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrashPoint {
    /// Neue Zeilen im Slab und gesynct, redb-Transaktion nicht bestätigt.
    BeforeCommit,
    /// redb bestätigt, `valid_until` der alten Zeilen noch nicht nachgezogen.
    AfterCommit,
}

/// Ein offener Mandant.
pub struct Store {
    dir: PathBuf,
    slab: Slab,
    db: Database,
    rows: u64,
    epoch: u64,
    durable: bool,
    /// Kopf steht auf dem Datenträger als `dirty`.
    header_dirty: bool,
    /// Kein sauberes Schließen mehr (nach `close` oder simuliertem Absturz).
    closed: bool,
    timings: OpenTimings,
    /// Abgeleiteter Index; `None` = alles über int8.
    rbq: Option<RabitqIndex>,
}

impl Source for Slab {
    fn row(&self, id: u64) -> (&[u8], f32) {
        let g = &self.header.geo;
        let at = row_at(g, id);
        let b = self.bytes();
        (
            &b[at.i8..at.i8 + g.i8_stride as usize],
            f32::from_bits(get_u32(b, at.scale)),
        )
    }
}

/// Prüft den Mandantennamen und liefert sein Verzeichnis unter `root`.
///
/// Erlaubt: 1 bis 128 Zeichen aus `A-Z a-z 0-9 - _ .`, nicht mit `.` beginnend.
pub fn tenant_dir(root: &Path, tenant: &str) -> Result<PathBuf> {
    let ok = !tenant.is_empty()
        && tenant.len() <= 128
        && !tenant.starts_with('.')
        && tenant
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'));
    if ok {
        Ok(root.join(tenant))
    } else {
        Err(StoreError::InvalidTenant)
    }
}

/// Verzeichnis eines Mandanten zum Öffnen. Ein Link könnte zu einem fremden führen und wird abgelehnt; ein
/// fehlendes Verzeichnis ist in Ordnung.
pub(crate) fn own_dir(root: &Path, tenant: &str) -> Result<PathBuf> {
    let dir = tenant_dir(root, tenant)?;
    match std::fs::symlink_metadata(&dir) {
        Ok(m) if !m.is_dir() => Err(StoreError::Symlink(dir)),
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
        _ => Ok(dir),
    }
}

/// Lässt unter `path` nur eine normale Datei oder nichts zu.
pub(crate) fn regular(path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(m) if !m.is_file() => Err(StoreError::Symlink(path.to_owned())),
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
    }
}

/// Kennbyte vor jedem Blob: Klartext.
const BLOB_RAW: u8 = 0;
/// Kennbyte vor jedem Blob: Zstd-Rahmen.
const BLOB_ZSTD: u8 = 1;

/// Zstd, aber nur wenn es kleiner wird. Gemessen (tests/bench.rs): kurze Texte
/// um 200 B werden mit Zstd-Stufe "Fastest" etwa 4 % größer, also bleiben sie roh.
fn compress(payload: &[u8]) -> Vec<u8> {
    let z = ruzstd::encoding::compress_to_vec(payload, ruzstd::encoding::CompressionLevel::Fastest);
    let mut out = Vec::with_capacity(1 + z.len().min(payload.len()));
    if z.len() < payload.len() {
        out.push(BLOB_ZSTD);
        out.extend_from_slice(&z);
    } else {
        out.push(BLOB_RAW);
        out.extend_from_slice(payload);
    }
    out
}

/// Entpackt einen Blob, der genau `len` Bytes ergeben muss. Mehr wird nie entpackt: ein beschädigter oder
/// untergeschobener Rahmen könnte sich sonst auf ein Vielfaches des Speichers ausdehnen.
pub(crate) fn decompress(blob: &[u8], len: u32) -> Result<Vec<u8>> {
    let len = len as usize;
    let wrong = || StoreError::Corrupt("Blob-Länge passt nicht zum Eintrag".into());
    match blob.split_first() {
        Some((&BLOB_RAW, rest)) if rest.len() == len => Ok(rest.to_vec()),
        Some((&BLOB_RAW, _)) => Err(wrong()),
        Some((&BLOB_ZSTD, rest)) => {
            let dec = ruzstd::decoding::StreamingDecoder::new(rest)
                .map_err(|e| StoreError::Corrupt(format!("Zstd-Rahmen: {e}")))?;
            // Auch `len` kommt von der Platte: nicht ungesehen Gigabytes belegen.
            let mut out = Vec::with_capacity(len.min(1 << 20));
            dec.take(len as u64 + 1).read_to_end(&mut out)?;
            if out.len() != len {
                return Err(wrong());
            }
            Ok(out)
        }
        _ => Err(StoreError::Corrupt("unbekanntes Blob-Kennbyte".into())),
    }
}

/// Wie ein Blob abgelegt ist (für Tests und Berichte).
#[doc(hidden)]
pub fn blob_is_compressed(payload: &[u8]) -> bool {
    compress(payload).first() == Some(&BLOB_ZSTD)
}

fn hash(payload: &[u8]) -> [u8; 32] {
    Sha256::digest(payload).into()
}

/// Spalten einer Zeile im Slab.
#[derive(Clone, Copy)]
struct RowAt {
    bits: usize,
    i8: usize,
    scale: usize,
    from: usize,
    until: usize,
}

#[inline]
fn row_at(g: &Geometry, row: u64) -> RowAt {
    let per = u64::from(g.chunk_rows);
    let base = g.chunk_base(row / per);
    let i = row % per;
    RowAt {
        bits: (base + g.off_bits + i * u64::from(g.bin_stride)) as usize,
        i8: (base + g.off_i8 + i * u64::from(g.i8_stride)) as usize,
        scale: (base + g.off_scale + i * 4) as usize,
        from: (base + g.off_valid_from + i * 8) as usize,
        until: (base + g.off_valid_until + i * 8) as usize,
    }
}

/// Die Spalten eines Chunks als Slices direkt im mmap (für `cortex-index`).
#[derive(Clone, Copy, Debug)]
pub struct ChunkView<'a> {
    /// ID der ersten Zeile dieses Chunks.
    pub first_row: u64,
    /// Belegte Zeilen in diesem Chunk.
    pub rows: usize,
    /// `rows * bin_stride` Bytes Bitvektoren.
    pub bits: &'a [u8],
    /// `rows * i8_stride` Bytes int8-Vektoren.
    pub i8: &'a [u8],
    /// `rows * 4` Bytes f32-Skalen (LE).
    pub scales: &'a [u8],
    /// `rows * 8` Bytes i64 `valid_from` (LE).
    pub valid_from: &'a [u8],
    /// `rows * 8` Bytes i64 `valid_until` (LE).
    pub valid_until: &'a [u8],
}

/// Iterator über die belegten Chunks, ohne Allokation.
pub struct Chunks<'a> {
    store: &'a Store,
    next: u64,
}

impl<'a> Iterator for Chunks<'a> {
    type Item = ChunkView<'a>;

    fn next(&mut self) -> Option<ChunkView<'a>> {
        let g = &self.store.slab.header.geo;
        let per = u64::from(g.chunk_rows);
        let first = self.next * per;
        if first >= self.store.rows {
            return None;
        }
        let rows = (self.store.rows - first).min(per) as usize;
        let base = g.chunk_base(self.next) as usize;
        let b = self.store.slab.bytes();
        let col = |off: u64, w: usize| {
            let s = base + off as usize;
            &b[s..s + rows * w]
        };
        self.next += 1;
        Some(ChunkView {
            first_row: first,
            rows,
            bits: col(g.off_bits, g.bin_stride as usize),
            i8: col(g.off_i8, g.i8_stride as usize),
            scales: col(g.off_scale, 4),
            valid_from: col(g.off_valid_from, 8),
            valid_until: col(g.off_valid_until, 8),
        })
    }
}

impl Store {
    /// Öffnet (oder legt an) den Mandanten `tenant` unter `root`.
    pub fn open_tenant(root: &Path, tenant: &str, opts: Options) -> Result<Store> {
        Store::open(&own_dir(root, tenant)?, opts)
    }

    /// Öffnet (oder legt an) einen Mandanten im Verzeichnis `dir`.
    ///
    /// Kaltstart = Datei sperren + mmap + Kopfprüfung (Magic, Version,
    /// Prüfsumme, Geometrie gegen Dateilänge) + redb öffnen + Zustand lesen.
    /// Kein Lesen der Vektoren, kein Netzwerk.
    pub fn open(dir: &Path, opts: Options) -> Result<Store> {
        let t0 = Instant::now();
        std::fs::create_dir_all(dir)?;
        let slab_path = dir.join(SLAB_FILE);
        let meta_path = dir.join(META_FILE);
        regular(&slab_path)?;
        regular(&meta_path)?;
        let builder = {
            let mut b = Database::builder();
            b.set_cache_size(opts.cache_bytes);
            b
        };

        let fresh = !slab_path.exists();
        let slab = if fresh {
            let geo = Geometry::new(opts.dim, opts.chunk_rows)?;
            if meta_path.exists() {
                return Err(StoreError::Corrupt("meta.redb ohne vectors.slab".into()));
            }
            Slab::create(&slab_path, geo)?
        } else {
            Slab::open(&slab_path)?
        };
        let t_slab = t0.elapsed();
        let geo = slab.header.geo;
        if geo.dim != opts.dim {
            return Err(StoreError::DimMismatch {
                stored: geo.dim,
                requested: opts.dim,
            });
        }

        let t1 = Instant::now();
        let db = if meta_path.exists() {
            builder.open(&meta_path).map_err(|e| match e {
                redb::DatabaseError::DatabaseAlreadyOpen => StoreError::Locked,
                e => e.into(),
            })?
        } else if slab.header.rows == 0 && slab.header.chunks == 0 {
            // Neu, oder ein Anlegen, das vor redb abgebrochen ist: leer, also gefahrlos.
            let db = builder.create(&meta_path)?;
            let w = db.begin_write()?;
            {
                w.open_table(ENTRIES)?;
                w.open_table(ENTRY_KEY)?;
                w.open_table(CURRENT)?;
                w.open_multimap_table(HISTORY)?;
                w.open_table(BLOBS)?;
                w.open_table(BLOB_REFS)?;
                let mut s = w.open_table(STATE)?;
                s.insert(K_ROWS, 0)?;
                s.insert(K_EPOCH, 0)?;
                s.insert(K_DIM, u64::from(geo.dim))?;
                s.insert(K_CHUNK_ROWS, u64::from(geo.chunk_rows))?;
            }
            w.commit()?;
            db
        } else {
            return Err(StoreError::Corrupt("vectors.slab hat Daten, meta.redb fehlt".into()));
        };
        let (rows, epoch, dim, chunk_rows) = {
            let r = db.begin_read()?;
            let s = r.open_table(STATE)?;
            let g = |k: &str| -> Result<u64> {
                s.get(k)?
                    .map(|v| v.value())
                    .ok_or_else(|| StoreError::Corrupt(format!("state.{k} fehlt")))
            };
            (g(K_ROWS)?, g(K_EPOCH)?, g(K_DIM)?, g(K_CHUNK_ROWS)?)
        };
        if dim != u64::from(geo.dim) || chunk_rows != u64::from(geo.chunk_rows) {
            return Err(StoreError::Corrupt("Geometrie in redb und Slab verschieden".into()));
        }
        let t_meta = t1.elapsed();

        let mut store = Store {
            dir: dir.to_owned(),
            slab,
            db,
            rows,
            epoch,
            durable: opts.durable,
            header_dirty: false,
            closed: false,
            timings: OpenTimings::default(),
            rbq: None,
        };
        let h = store.slab.header;
        let clean = h.state == STATE_CLEAN && h.rows == rows && h.epoch == epoch;
        let mut t_repair = None;
        if !clean {
            let t2 = Instant::now();
            store.repair()?;
            t_repair = Some(t2.elapsed());
        }
        store.load_rabitq();
        store.timings = OpenTimings {
            slab: t_slab,
            meta: t_meta,
            repair: t_repair,
            total: t0.elapsed(),
        };
        Ok(store)
    }

    /// Nach unsauberem Ende: Chunkzahl aus der Dateilänge, Zeitspalten aus redb.
    fn repair(&mut self) -> Result<()> {
        let g = self.slab.header.geo;
        let on_disk = (self.slab.file_len() - crate::slab::HEADER_LEN) / g.chunk_bytes;
        self.slab.header.chunks = self.slab.header.chunks.max(on_disk);
        if self.rows > self.slab.header.chunks * u64::from(g.chunk_rows) {
            return Err(StoreError::Corrupt(format!(
                "redb kennt {} Zeilen, der Slab hat nur Platz für {}",
                self.rows,
                self.slab.header.chunks * u64::from(g.chunk_rows)
            )));
        }
        self.mark_dirty()?;
        let r = self.db.begin_read()?;
        let entries = r.open_table(ENTRIES)?;
        if entries.len()? != self.rows {
            return Err(StoreError::Corrupt("Anzahl Einträge != state.rows".into()));
        }
        for item in entries.iter()? {
            let (id, rec) = item?;
            let id = id.value();
            let rec = EntryRecord::decode(rec.value()).ok_or_else(|| StoreError::Corrupt("Satzlänge".into()))?;
            if id >= self.rows {
                return Err(StoreError::Corrupt(format!("Eintrag {id} hinter state.rows")));
            }
            let at = row_at(&g, id);
            let b = self.slab.bytes_mut();
            b[at.from..at.from + 8].copy_from_slice(&rec.valid_from.to_le_bytes());
            b[at.until..at.until + 8].copy_from_slice(&rec.valid_until.to_le_bytes());
        }
        self.write_clean_header()
    }

    fn mark_dirty(&mut self) -> Result<()> {
        if !self.header_dirty {
            self.slab.header.state = STATE_DIRTY;
            self.slab.write_header()?;
            self.header_dirty = true;
        }
        Ok(())
    }

    fn write_clean_header(&mut self) -> Result<()> {
        self.slab.sync()?;
        self.slab.header = Header {
            state: STATE_CLEAN,
            rows: self.rows,
            epoch: self.epoch,
            ..self.slab.header
        };
        self.slab.write_header()?;
        self.header_dirty = false;
        Ok(())
    }

    /// Schließt sauber: msync, Kopf `clean` mit Zeilenzahl und Epoche.
    pub fn close(mut self) -> Result<()> {
        self.closed = true;
        self.write_clean_header()
    }

    /// Zeiten des Öffnens.
    pub fn open_timings(&self) -> OpenTimings {
        self.timings
    }

    /// Verzeichnis des Mandanten.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Anzahl Zeilen (= Einträge, alle Fassungen).
    pub fn len(&self) -> u64 {
        self.rows
    }

    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    pub fn dim(&self) -> u32 {
        self.slab.header.geo.dim
    }

    /// Geometrie des Slabs (Offsets, Strides).
    pub fn geometry(&self) -> Geometry {
        self.slab.header.geo
    }

    /// Übernimmt `batch` atomar. Liefert die IDs der neuen Fassungen in der
    /// Reihenfolge der `put`-Aufrufe.
    pub fn apply(&mut self, batch: &WriteBatch) -> Result<Vec<u64>> {
        self.apply_inner(batch, None)
    }

    /// Nur für Absturztests: wie [`Store::apply`], bricht aber an `point` ab und
    /// lässt den Speicher in dem Zustand, den ein Prozessabbruch dort hinterließe
    /// (kein sauberes Schließen mehr).
    #[doc(hidden)]
    pub fn apply_and_crash(mut self, batch: &WriteBatch, point: CrashPoint) -> Result<()> {
        let r = self.apply_inner(batch, Some(point));
        self.closed = true;
        r.map(|_| ())
    }

    fn validate(&self, batch: &WriteBatch) -> Result<u64> {
        let dim = self.dim() as usize;
        let mut puts = 0u64;
        for op in &batch.ops {
            match op {
                Op::Put {
                    key,
                    payload,
                    vector,
                    valid_from,
                    ..
                } => {
                    if vector.len() != dim {
                        return Err(StoreError::InvalidInput("Vektorlänge != dim"));
                    }
                    if !vector.iter().all(|x| x.is_finite()) {
                        return Err(StoreError::InvalidInput("Vektor enthält NaN oder Unendlich"));
                    }
                    if *valid_from == OPEN {
                        return Err(StoreError::InvalidInput("valid_from darf nicht i64::MAX sein"));
                    }
                    if key.is_empty() || key.len() > 4096 {
                        return Err(StoreError::InvalidInput("Schlüssel leer oder länger als 4096 Bytes"));
                    }
                    if payload.len() > u32::MAX as usize {
                        return Err(StoreError::InvalidInput("Nutzlast > 4 GiB"));
                    }
                    puts += 1;
                }
                Op::Retract { at, .. } => {
                    if *at == OPEN {
                        return Err(StoreError::InvalidInput("Rückzugszeit darf nicht i64::MAX sein"));
                    }
                }
            }
        }
        Ok(puts)
    }

    fn apply_inner(&mut self, batch: &WriteBatch, crash: Option<CrashPoint>) -> Result<Vec<u64>> {
        if self.closed {
            return Err(StoreError::InvalidInput("Speicher ist geschlossen"));
        }
        let puts = self.validate(batch)?;
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let g = self.slab.header.geo;
        let base = self.rows;

        // 1. + 2.: Kopf dirty, neue Zeilen hinter die bestätigte Zahl, sync.
        self.mark_dirty()?;
        let chunks_before = self.slab.header.chunks;
        self.slab.reserve_rows(base + puts)?;
        if self.slab.header.chunks != chunks_before {
            self.slab.write_header()?;
        }
        let mut row = base;
        for op in &batch.ops {
            if let Op::Put { vector, valid_from, .. } = op {
                let at = row_at(&g, row);
                let b = self.slab.bytes_mut();
                quant::encode_bits(vector, &mut b[at.bits..at.bits + g.bin_stride as usize]);
                let scale = quant::encode_i8(vector, &mut b[at.i8..at.i8 + g.i8_stride as usize]);
                b[at.scale..at.scale + 4].copy_from_slice(&scale.to_le_bytes());
                b[at.from..at.from + 8].copy_from_slice(&valid_from.to_le_bytes());
                b[at.until..at.until + 8].copy_from_slice(&OPEN.to_le_bytes());
                row += 1;
            }
        }
        if self.durable {
            self.slab.sync()?;
        }
        if crash == Some(CrashPoint::BeforeCommit) {
            return Ok(Vec::new());
        }

        // 3.: redb.
        let mut patches: Vec<(u64, i64)> = Vec::new();
        let mut ids = Vec::with_capacity(puts as usize);
        let mut w = self.db.begin_write()?;
        w.set_durability(if self.durable {
            Durability::Immediate
        } else {
            Durability::None
        })?;
        {
            let mut entries = w.open_table(ENTRIES)?;
            let mut entry_key = w.open_table(ENTRY_KEY)?;
            let mut current = w.open_table(CURRENT)?;
            let mut history = w.open_multimap_table(HISTORY)?;
            let mut blobs = w.open_table(BLOBS)?;
            let mut refs = w.open_table(BLOB_REFS)?;
            let mut next = base;
            for op in &batch.ops {
                match op {
                    Op::Put {
                        key,
                        payload,
                        valid_from,
                        recorded_at,
                        ..
                    } => {
                        let id = next;
                        next += 1;
                        let h = hash(payload);
                        let n = refs.get(h)?.map(|v| v.value()).unwrap_or(0);
                        if n == 0 {
                            blobs.insert(h, compress(payload).as_slice())?;
                        }
                        refs.insert(h, n + 1)?;
                        let old = current.get(key.as_str())?.map(|v| v.value());
                        if let Some(old) = old {
                            let mut rec = read_record(&entries, old)?;
                            if rec.superseded_by == NONE {
                                rec.valid_until = (*valid_from).clamp(rec.valid_from, rec.valid_until);
                                rec.superseded_by = id;
                                entries.insert(old, rec.encode().as_slice())?;
                                patches.push((old, rec.valid_until));
                            }
                        }
                        let rec = EntryRecord {
                            valid_from: *valid_from,
                            valid_until: OPEN,
                            recorded_at: *recorded_at,
                            superseded_by: NONE,
                            hash: h,
                            payload_len: payload.len() as u32,
                        };
                        entries.insert(id, rec.encode().as_slice())?;
                        entry_key.insert(id, key.as_str())?;
                        current.insert(key.as_str(), id)?;
                        history.insert(key.as_str(), id)?;
                        ids.push(id);
                    }
                    Op::Retract { key, at } => {
                        let cur = current.get(key.as_str())?.map(|v| v.value());
                        if let Some(cur) = cur {
                            let mut rec = read_record(&entries, cur)?;
                            if rec.valid_until == OPEN {
                                rec.valid_until = (*at).max(rec.valid_from);
                                entries.insert(cur, rec.encode().as_slice())?;
                                patches.push((cur, rec.valid_until));
                            }
                        }
                    }
                }
            }
            let mut s = w.open_table(STATE)?;
            s.insert(K_ROWS, base + puts)?;
            s.insert(K_EPOCH, self.epoch + 1)?;
        }
        w.commit()?;
        self.rows = base + puts;
        self.epoch += 1;
        if crash == Some(CrashPoint::AfterCommit) {
            return Ok(ids);
        }

        // 4.: verdrängte Zeilen nachziehen. Kopf ist dirty, ein Absturz hier wird repariert.
        let b = self.slab.bytes_mut();
        for (r, until) in patches {
            let at = row_at(&g, r);
            b[at.until..at.until + 8].copy_from_slice(&until.to_le_bytes());
        }
        Ok(ids)
    }

    /// Eigenständiger Lesestand: kostet eine redb-Lesetransaktion und hält danach weder Suche
    /// noch Schreiber auf. Näheres in [`crate::snapshot`].
    pub fn snapshot(&self) -> Result<StoreSnapshot> {
        StoreSnapshot::new(&self.dir, self.db.begin_read()?)
    }

    /// Eintrag `id`.
    pub fn entry(&self, id: u64) -> Result<Option<Entry>> {
        let r = self.db.begin_read()?;
        let entries = r.open_table(ENTRIES)?;
        let keys = r.open_table(ENTRY_KEY)?;
        let Some(rec) = entries.get(id)? else { return Ok(None) };
        let rec = EntryRecord::decode(rec.value()).ok_or_else(|| StoreError::Corrupt("Satzlänge".into()))?;
        let key = keys.get(id)?.map(|k| k.value().to_owned()).unwrap_or_default();
        Ok(Some(to_entry(id, key, rec)))
    }

    /// Jüngste Fassung von `key` (auch wenn zurückgezogen).
    pub fn latest(&self, key: &str) -> Result<Option<Entry>> {
        let id = {
            let r = self.db.begin_read()?;
            let cur = r.open_table(CURRENT)?;
            let id = cur.get(key)?.map(|v| v.value());
            id
        };
        match id {
            Some(id) => self.entry(id),
            None => Ok(None),
        }
    }

    /// Alle Fassungen von `key`, aufsteigend nach ID.
    pub fn history(&self, key: &str) -> Result<Vec<Entry>> {
        let ids: Vec<u64> = {
            let r = self.db.begin_read()?;
            let h = r.open_multimap_table(HISTORY)?;
            let mut v = Vec::new();
            for id in h.get(key)? {
                v.push(id?.value());
            }
            v
        };
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(e) = self.entry(id)? {
                out.push(e);
            }
        }
        Ok(out)
    }

    /// Die Fassung von `key`, die zur Gültigkeitszeit `t` galt.
    pub fn as_of(&self, key: &str, t: i64) -> Result<Option<Entry>> {
        Ok(self
            .history(key)?
            .into_iter()
            .rev()
            .find(|e| e.valid_from <= t && t < e.valid_until))
    }

    /// Nutzlast von `id`, entpackt.
    pub fn payload(&self, id: u64) -> Result<Option<Vec<u8>>> {
        let r = self.db.begin_read()?;
        let entries = r.open_table(ENTRIES)?;
        let Some(rec) = entries.get(id)? else { return Ok(None) };
        let rec = EntryRecord::decode(rec.value()).ok_or_else(|| StoreError::Corrupt("Satzlänge".into()))?;
        let blobs = r.open_table(BLOBS)?;
        let blob = blobs
            .get(rec.hash)?
            .ok_or_else(|| StoreError::Corrupt(format!("Blob zu {id} fehlt")))?;
        decompress(blob.value(), rec.payload_len).map(Some)
    }

    /// Zero-Copy-Sicht auf die belegten Chunks.
    pub fn chunks(&self) -> Chunks<'_> {
        Chunks { store: self, next: 0 }
    }

    /// Bitzeile von `id`, direkt aus dem mmap.
    pub fn row_bits(&self, id: u64) -> Option<&[u8]> {
        (id < self.rows).then(|| {
            let g = &self.slab.header.geo;
            let at = row_at(g, id);
            &self.slab.bytes()[at.bits..at.bits + g.bin_stride as usize]
        })
    }

    /// Kopiert die int8-Zeile von `id` nach `out` (genau `i8_stride` Bytes) und
    /// liefert ihre Skala. Allokiert nichts.
    ///
    /// Anders als [`Store::chunks`] liest dieser Weg per `pread` statt über die
    /// Abbildung: die Seiten zählen nicht zum residenten Speicher des Prozesses,
    /// und ein Lesefehler ist ein `Err` statt eines `SIGBUS`. Gedacht für
    /// Aufrufer mit eigenem, begrenztem Cache (`cortex-cascade`).
    pub fn read_i8(&self, id: u64, out: &mut [u8]) -> Result<f32> {
        let g = &self.slab.header.geo;
        if id >= self.rows {
            return Err(StoreError::InvalidInput("Zeile gibt es nicht"));
        }
        if out.len() != g.i8_stride as usize {
            return Err(StoreError::InvalidInput("Puffer != i8_stride"));
        }
        let at = row_at(g, id);
        self.slab.read_at(out, at.i8)?;
        let mut scale = [0u8; 4];
        self.slab.read_at(&mut scale, at.scale)?;
        Ok(f32::from_le_bytes(scale))
    }

    /// Phase 1: Hamming-Scan über alle Zeilen, die `filter` zulässt.
    /// `out` erhält die `out.k()` nächsten Zeilen mit `score = -Abstand`.
    /// Allokiert nichts.
    pub fn scan_hamming(&self, q: &Query, filter: Filter, out: &mut TopK) -> Result<()> {
        if q.dim != self.dim() {
            return Err(StoreError::InvalidInput("Anfrage hat falsche Dimension"));
        }
        out.clear();
        let bs = self.slab.header.geo.bin_stride as usize;
        for c in self.chunks() {
            let check_time = filter != Filter::All;
            for i in 0..c.rows {
                if check_time {
                    let from = get_i64(c.valid_from, i * 8);
                    let until = get_i64(c.valid_until, i * 8);
                    if !filter.admits(from, until) {
                        continue;
                    }
                }
                let d = quant::hamming(&c.bits[i * bs..(i + 1) * bs], &q.bits);
                let score = -(d as f32);
                if let Some(w) = out.full_worst() {
                    if score < w.score {
                        continue;
                    }
                }
                out.push(Hit {
                    id: c.first_row + i as u64,
                    score,
                });
            }
        }
        Ok(())
    }

    /// Hamming-Kandidaten (`candidates.k()` Stück), danach int8-Rescore in `out`
    /// (`score ≈ Skalarprodukt`). Beide Listen gibt der Aufrufer vor; die Suche
    /// selbst allokiert nichts.
    pub fn search(&self, q: &Query, filter: Filter, candidates: &mut TopK, out: &mut TopK) -> Result<()> {
        self.scan_hamming(q, filter, candidates)?;
        out.clear();
        for h in candidates.hits() {
            out.push(Hit {
                id: h.id,
                score: self.rescore(h.id, q),
            });
        }
        Ok(())
    }

    /// Blendet `vectors.rbq` ein. Eine Datei, die nicht zum Bestand passt, wird gelöscht:
    /// bliebe sie liegen, könnte sie nach weiterem Wachstum fälschlich wieder passen.
    fn load_rabitq(&mut self) {
        self.rbq = None;
        let path = self.dir.join(RABITQ_FILE);
        let _ = std::fs::remove_file(path.with_extension("rbq.tmp")); // Rest eines abgebrochenen Baus
        match RabitqIndex::open(&path) {
            Ok(x) if x.dim() == self.dim() && x.rows() <= self.rows && x.epoch() <= self.epoch => self.rbq = Some(x),
            Err(StoreError::Io(_)) => {} // fehlt oder gerade nicht lesbar
            _ => {
                let _ = std::fs::remove_file(&path);
            }
        }
    }

    /// Baut den RaBitQ-Index für alle Zeilen (neu, erweitert oder repariert).
    /// Unbeschädigte volle Segmente werden übernommen. Schlägt der Bau fehl, bleibt
    /// der bisherige Index in Gebrauch.
    pub fn build_rabitq(&mut self) -> Result<BuildReport> {
        let path = self.dir.join(RABITQ_FILE);
        let old = self.rbq.as_ref();
        let report = rabitq_index::write(&path, self.dim(), self.rows, self.epoch, &self.slab, old)?;
        self.load_rabitq();
        Ok(report)
    }

    /// Zeilen, die der RaBitQ-Index abdeckt (0 = kein Index).
    pub fn rabitq_rows(&self) -> u64 {
        self.rbq.as_ref().map_or(0, RabitqIndex::rows)
    }

    /// Liest alle Vektordaten und vergleicht die Prüfsummen von Index und Quelle.
    pub fn scrub(&self) -> ScrubReport {
        let mut r = ScrubReport {
            uncovered_rows: self.rows - self.rabitq_rows(),
            ..ScrubReport::default()
        };
        if let Some(x) = &self.rbq {
            r.segments = x.segments();
            r.bad_codes = (0..x.segments()).filter(|&s| !x.check(s)).collect();
            r.bad_source = (0..x.segments()).filter(|&s| !x.source_ok(s, &self.slab)).collect();
        }
        r
    }

    /// Bereitet eine Anfrage für [`Store::search_rabitq`] vor. Sie gilt für den jetzigen
    /// Index; nach [`Store::build_rabitq`] neu bauen (die Suche lehnt eine alte ab).
    pub fn rabitq_query(&self, v: &[f32]) -> Result<RabitqQuery> {
        match &self.rbq {
            Some(x) => RabitqQuery::new(x.frame(), v),
            None => RabitqQuery::new(&Frame::plain(Rotation::standard(self.dim())?), v),
        }
    }

    #[inline]
    fn admits(&self, id: u64, filter: Filter) -> bool {
        if filter == Filter::All {
            return true;
        }
        let at = row_at(&self.slab.header.geo, id);
        let b = self.slab.bytes();
        filter.admits(get_i64(b, at.from), get_i64(b, at.until))
    }

    /// int8-Skalarprodukt einer Zeile. Eine beschädigte Skala (NaN, Unendlich) stellt die
    /// Zeile ans Ende, statt sie über `total_cmp` nach vorn zu bringen.
    #[inline]
    fn rescore(&self, id: u64, q: &Query) -> f32 {
        let (row, scale) = self.slab.row(id);
        let s = kernels::dot_i8(row, &q.q8) as f32 * scale * q.scale;
        if s.is_finite() {
            s
        } else {
            f32::NEG_INFINITY
        }
    }

    /// Suche über den RaBitQ-Index mit selektiver int8-Verfeinerung.
    ///
    /// 1. Alle Zeilen mit dem 1-Bit-Schätzer bewerten (transponierte Blöcke).
    /// 2. Die `k` besten Schätzungen mit int8 nachrechnen: ergibt die Schwelle.
    /// 3. Nur Zeilen, deren obere Schranke die Schwelle erreicht, nachrechnen, in
    ///    absteigender Reihenfolge der Schranke und bis keine mehr hineinkommen kann.
    ///
    /// Zeilen hinter dem Index und beschädigte Segmente laufen vollständig über int8.
    /// Allokiert nichts, sobald `scratch` für diese Größe eingelaufen ist.
    pub fn search_rabitq(
        &self,
        q: &RabitqQuery,
        filter: Filter,
        params: RabitqParams,
        scratch: &mut RabitqScratch,
        out: &mut TopK,
    ) -> Result<RabitqStats> {
        if q.q8.dim != self.dim() {
            return Err(StoreError::InvalidInput("Anfrage hat falsche Dimension"));
        }
        if !(params.eps.is_finite() && params.eps >= 0.0) || params.max_refine == 0 {
            return Err(StoreError::InvalidInput(
                "eps muss endlich und >= 0 sein, max_refine >= 1",
            ));
        }
        if self.rbq.as_ref().is_some_and(|x| x.frame().id() != q.frame_id()) {
            return Err(StoreError::InvalidInput(
                "Anfrage wurde für einen anderen Index-Stand gebaut",
            ));
        }
        let mut st = RabitqStats::default();
        out.clear();
        let full = |ids: std::ops::Range<u64>, out: &mut TopK| {
            for id in ids {
                if self.admits(id, filter) {
                    out.push(Hit {
                        id,
                        score: self.rescore(id, &q.q8),
                    });
                }
            }
        };
        let covered = self.rabitq_rows();
        full(covered..self.rows, out);
        st.int8_rows = self.rows - covered;
        let Some(x) = &self.rbq else { return Ok(st) };

        let RabitqScratch { acc, cand, seeds } = scratch;
        if seeds.k() != out.k() {
            *seeds = TopK::new(out.k());
        }
        seeds.clear();
        acc.resize((covered as usize).next_multiple_of(BLOCK), 0);
        let p = q.bound_params(params.eps);
        debug_assert_eq!(q.code_dim() / 8 * BLOCK + 8 * BLOCK, x.block_len());
        let mut est = [0.0f32; BLOCK];
        let mut ub = [0.0f32; BLOCK];

        // 1.
        for s in 0..x.segments() {
            let first = (s * SEG_ROWS) as u64;
            let n = x.seg_rows(s);
            let Some(seg) = x.segment(s) else {
                full(first..first + n as u64, out);
                st.int8_rows += n as u64;
                st.bad_segments += 1;
                continue;
            };
            st.coded_rows += n as u64;
            let acc = &mut acc[s * SEG_ROWS..];
            for (b, (block, a)) in seg
                .chunks_exact(x.block_len())
                .zip(acc.as_chunks_mut::<BLOCK>().0)
                .enumerate()
            {
                let (codes, inv, gam) = split_block(block);
                kernels::scan_block(codes, &q.lut, a);
                kernels::estimate_block(&p, &inv, &gam, a, &mut est);
                let floor = seeds.full_worst().map_or(f32::NEG_INFINITY, |h| h.score);
                for (i, &e) in est.iter().enumerate().take(n - b * BLOCK) {
                    let id = first + (b * BLOCK + i) as u64;
                    if e > floor && self.admits(id, filter) {
                        seeds.push(Hit { id, score: e });
                    }
                }
            }
        }

        // 2.
        for h in seeds.hits() {
            out.push(Hit {
                id: h.id,
                score: self.rescore(h.id, &q.q8),
            });
        }
        st.refined = seeds.hits().len() as u64;

        // 3. Die Liste wird bei doppelter Länge auf die besten `max_refine` gestutzt.
        let mut floor = out.full_worst().map_or(f32::NEG_INFINITY, |h| h.score);
        let cap = params.max_refine.min(covered as usize).max(1);
        cand.clear();
        cand.reserve(2 * cap);
        let order = |a: &Hit, b: &Hit| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id));
        for s in 0..x.segments() {
            let first = (s * SEG_ROWS) as u64;
            let n = x.seg_rows(s);
            let Some(seg) = x.segment(s) else { continue };
            let acc = &acc[s * SEG_ROWS..];
            for (b, (block, a)) in seg
                .chunks_exact(x.block_len())
                .zip(acc.as_chunks::<BLOCK>().0)
                .enumerate()
            {
                let (_, inv, gam) = split_block(block);
                kernels::bounds_block(&p, &inv, &gam, a, &mut ub);
                for (i, &u) in ub.iter().enumerate().take(n - b * BLOCK) {
                    let id = first + (b * BLOCK + i) as u64;
                    if u < floor || !self.admits(id, filter) || seeds.hits().iter().any(|h| h.id == id) {
                        continue;
                    }
                    if cand.len() == 2 * cap {
                        cand.select_nth_unstable_by(cap - 1, order);
                        cand.truncate(cap);
                        floor = floor.max(cand[cap - 1].score);
                        st.truncated = true;
                    }
                    cand.push(Hit { id, score: u });
                }
            }
        }
        cand.sort_unstable_by(order);
        for (i, h) in cand.iter().enumerate() {
            if out.full_worst().is_some_and(|w| h.score < w.score) {
                st.truncated = false; // die Schranke hat vor dem Deckel geendet
                break;
            }
            if i == cap {
                st.truncated = true;
                break;
            }
            if let Some(next) = cand.get(i + PREFETCH_AHEAD) {
                kernels::prefetch(self.slab.row(next.id).0);
            }
            out.push(Hit {
                id: h.id,
                score: self.rescore(h.id, &q.q8),
            });
            st.refined += 1;
        }
        Ok(st)
    }

    /// Bytes, die dieser Mandant höchstens im Seitencache belegen kann (alle Dateien).
    pub fn mapped_bytes(&self) -> Result<u64> {
        let meta = std::fs::metadata(self.dir.join(META_FILE))?.len();
        Ok(self.slab.file_len() + meta + self.rbq.as_ref().map_or(0, RabitqIndex::bytes))
    }

    /// Verdichtet `meta.redb` (gibt freie Seiten an das Dateisystem zurück).
    /// Braucht exklusiven Zugriff; sinnvoll nach großen Importen.
    pub fn compact(&mut self) -> Result<bool> {
        self.db
            .compact(redb::CompactionMode::Maximum)
            .map_err(|e| StoreError::Db(e.into()))
    }

    /// Größen für Berichte.
    pub fn stats(&self) -> Result<Stats> {
        let r = self.db.begin_read()?;
        let t = r.open_table(BLOBS)?;
        let mut blob_bytes = 0u64;
        for item in t.iter()? {
            blob_bytes += item?.1.value().len() as u64;
        }
        let meta_bytes = std::fs::metadata(self.dir.join(META_FILE))?.len();
        Ok(Stats {
            rows: self.rows,
            blobs: t.len()?,
            blob_bytes,
            slab_bytes: self.slab.file_len(),
            meta_bytes,
        })
    }

    /// Prüft alle Invarianten zwischen Slab und redb (liest alles; für Tests und Betrieb).
    pub fn verify(&self) -> Result<VerifyReport> {
        let bad = |m: String| Err(StoreError::Corrupt(m));
        let g = self.slab.header.geo;
        let r = self.db.begin_read()?;
        let entries = r.open_table(ENTRIES)?;
        let keys = r.open_table(ENTRY_KEY)?;
        let current = r.open_table(CURRENT)?;
        let blobs = r.open_table(BLOBS)?;
        let refs = r.open_table(BLOB_REFS)?;
        if entries.len()? != self.rows || keys.len()? != self.rows {
            return bad(format!(
                "{} Einträge / {} Schlüssel, aber {} Zeilen",
                entries.len()?,
                keys.len()?,
                self.rows
            ));
        }
        let mut counted: std::collections::BTreeMap<[u8; 32], (u64, u32)> = Default::default();
        let b = self.slab.bytes();
        for item in entries.iter()? {
            let (id, rec) = item?;
            let id = id.value();
            let Some(rec) = EntryRecord::decode(rec.value()) else {
                return bad(format!("Satz {id}"));
            };
            if id >= self.rows {
                return bad(format!("Eintrag {id} hinter rows"));
            }
            let at = row_at(&g, id);
            if get_i64(b, at.from) != rec.valid_from || get_i64(b, at.until) != rec.valid_until {
                return bad(format!("Zeitspalten von Zeile {id} weichen von redb ab"));
            }
            if rec.valid_until < rec.valid_from {
                return bad(format!("Eintrag {id}: valid_until < valid_from"));
            }
            if rec.superseded_by != NONE && (rec.superseded_by <= id || rec.superseded_by >= self.rows) {
                return bad(format!("Eintrag {id}: superseded_by {} ungültig", rec.superseded_by));
            }
            let (n, len) = counted.entry(rec.hash).or_insert((0, rec.payload_len));
            if *len != rec.payload_len {
                return bad(format!("Eintrag {id}: Länge passt nicht zum Blob"));
            }
            *n += 1;
        }
        if refs.len()? != counted.len() as u64 || blobs.len()? != counted.len() as u64 {
            return bad("Blob-Anzahl passt nicht zu den Einträgen".into());
        }
        for (h, (n, len)) in &counted {
            if refs.get(*h)?.map(|v| v.value()) != Some(*n) {
                return bad("Referenzzähler falsch".into());
            }
            let Some(blob) = blobs.get(*h)? else {
                return bad("Blob fehlt".into());
            };
            let plain = decompress(blob.value(), *len)?;
            if hash(&plain) != *h {
                return bad("Blob-Inhalt passt nicht zu seiner Adresse".into());
            }
        }
        for item in current.iter()? {
            let (k, id) = item?;
            let id = id.value();
            if keys.get(id)?.map(|v| v.value() == k.value()) != Some(true) {
                return bad(format!("current[{}] zeigt auf fremden Eintrag", k.value()));
            }
            if read_record(&entries, id)?.superseded_by != NONE {
                return bad(format!("current[{}] ist verdrängt", k.value()));
            }
        }
        Ok(VerifyReport {
            entries: self.rows,
            blobs: counted.len() as u64,
            current_keys: current.len()?,
        })
    }
}

fn read_record(t: &impl ReadableTable<u64, &'static [u8]>, id: u64) -> Result<EntryRecord> {
    let v = t
        .get(id)?
        .ok_or_else(|| StoreError::Corrupt(format!("Eintrag {id} fehlt")))?;
    EntryRecord::decode(v.value()).ok_or_else(|| StoreError::Corrupt("Satzlänge".into()))
}

pub(crate) fn to_entry(id: u64, key: String, r: EntryRecord) -> Entry {
    Entry {
        id,
        key,
        valid_from: r.valid_from,
        valid_until: r.valid_until,
        recorded_at: r.recorded_at,
        superseded_by: (r.superseded_by != NONE).then_some(r.superseded_by),
        content_hash: r.hash,
        payload_len: r.payload_len,
    }
}

impl std::fmt::Debug for Store {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Store")
            .field("dir", &self.dir)
            .field("rows", &self.rows)
            .field("epoch", &self.epoch)
            .field("geometry", &self.slab.header.geo)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for Chunks<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Chunks")
            .field("next", &self.next)
            .finish_non_exhaustive()
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        if !self.closed {
            // Bestmöglich sauber schließen; scheitert es, repariert das nächste Öffnen.
            let _ = self.write_clean_header();
        }
    }
}
