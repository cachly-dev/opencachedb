//! openCacheDB: Einzelzugriff, Upsert und Tombstone je `(tenant_id, record_id)`.
//!
//! ```text
//! <ziel>/.lock                                   ein Prozess je Ziel
//!       /.records-wal/<nr>.wal                         Änderungen, die noch in keiner Datei stehen, eine je Spur
//!       /<tenant_id>/records/<art>-<seq>-….parquet
//!            b = Paket, d = Änderungen aus dem WAL, c = verdichteter Stand
//! ```
//!
//! **Lesen.** [`HotStore::get`] fragt nur den Index im Speicher (`index.rs`), nie eine Datei und nie
//! SQL. Der Index hält jede lebende Zeile; was nicht darin steht, gibt es nicht.
//!
//! **Schreiben.** Erst dauerhaft, dann sichtbar: Einzeländerungen und einzelne kleine Pakete gehen ins WAL,
//! alle anderen Pakete in eine eigene Parquet-Datei, danach in den Index. Jede Zeile trägt eine `seq`; die höchste gewinnt, im
//! Index, beim Start und in den Auswertungen.
//!
//! **Verdichten.** `c-<seq>` ersetzt alle Dateien des Mandanten bis einschließlich `<seq>`. Leser
//! übergehen diese am Namen, das Umbenennen einer Datei schaltet also alles auf einmal um.

#![forbid(unsafe_code)]
#![warn(missing_debug_implementations)]

mod codec;
#[cfg(feature = "experimental-storage-native-rerank")]
pub mod fusion;
mod index;
#[cfg(feature = "experimental-storage-native-rerank")]
mod slab;
mod table;
mod wal;

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::{self, File, TryLockError};
use std::hash::{BuildHasher, RandomState};
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard};

#[cfg(feature = "experimental-ocdb-100x")]
pub use codec::{decode as decode_event, encode as encode_event};
use index::{cost, PointIndex};
pub use opencachedb_ingest::{EventKind, TenantId, UsageEvent, MAX_HASH_BYTES};
use table::Row;
use wal::Wal;

/// Verzeichnis der Tabelle unter dem Mandanten.
pub const TABLE_DIR: &str = "records";
/// Eigenes WAL. In `.wal` steht das von `opencachedb-ingest`, in einem anderen Format; beide dürfen dasselbe Ziel
/// benutzen.
pub const WAL_DIR: &str = ".records-wal";
/// Längste `record_id` in Byte.
pub const MAX_KEY_BYTES: usize = 255;
/// Höhere `seq` und WAL-Nummern vergibt der Speicher nie; dahinter liefe das Hochzählen über, und neue Fassungen
/// verlören gegen alte.
const MAX_SEQ: u64 = u64::MAX / 2;
/// Größte wirksame Obergrenze des Index: 16 GiB. Das sind im Mittel 64 MiB je Scherbe, ein Vierundsechzigstel
/// dessen, was eine Scherbe adressieren kann; eine Scherbe, die so viel mehr bekäme, gibt der Hash nicht her.
pub const MAX_INDEX_BYTES: usize = {
    let max = 1u64 << 34;
    if max < usize::MAX as u64 {
        max as usize
    } else {
        usize::MAX
    }
};

#[derive(Debug)]
pub enum HotError {
    /// `record_id` ist leer oder länger als [`MAX_KEY_BYTES`].
    InvalidKey,
    EmptyBatch,
    /// Mehr Zeilen als `max_rows` oder ein `query_hash` über [`MAX_HASH_BYTES`].
    TooLarge,
    /// Die Zeilen passen nicht mehr in `max_index_bytes`. Geschrieben wurde nichts.
    IndexFull,
    /// Ein anderer Prozess hat das Ziel geöffnet.
    Locked,
    /// Ein Schreiben ins WAL ist fehlgeschlagen. Lesen geht weiter, Schreiben erst nach neuem Öffnen.
    WalFailed,
    Symlink(PathBuf),
    /// Im Ordner eines Mandanten liegt eine Zeile eines anderen.
    ForeignRow(PathBuf),
    Corrupt(PathBuf),
    Parquet(parquet::errors::ParquetError),
    Io(io::Error),
}

impl fmt::Display for HotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidKey => write!(f, "record_id fehlt oder ist zu lang"),
            Self::EmptyBatch => write!(f, "leeres Paket"),
            Self::TooLarge => write!(f, "Paket hat zu viele Zeilen oder einen zu langen query_hash"),
            Self::IndexFull => write!(f, "Speicherbudget des Punkt-Index erschöpft"),
            Self::Locked => write!(f, "ein anderer Prozess hat das Ziel geöffnet"),
            Self::WalFailed => write!(f, "WAL nicht beschreibbar, bitte neu öffnen"),
            Self::Symlink(p) => write!(f, "Link oder Sonderdatei: {}", p.display()),
            Self::ForeignRow(p) => write!(f, "Zeile eines anderen Mandanten in {}", p.display()),
            Self::Corrupt(p) => write!(f, "beschädigte Datei: {}", p.display()),
            Self::Parquet(e) => write!(f, "Parquet: {e}"),
            Self::Io(e) => write!(f, "E/A-Fehler: {e}"),
        }
    }
}

impl std::error::Error for HotError {}

impl From<io::Error> for HotError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<parquet::errors::ParquetError> for HotError {
    fn from(e: parquet::errors::ParquetError) -> Self {
        Self::Parquet(e)
    }
}
impl From<arrow_schema::ArrowError> for HotError {
    fn from(e: arrow_schema::ArrowError) -> Self {
        Self::Parquet(e.into())
    }
}

pub type Result<T> = std::result::Result<T, HotError>;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Obergrenze für den Index. Ist sie erreicht, scheitern neue Zeilen mit
    /// [`HotError::IndexFull`]; verdrängt wird nichts, sonst hieße „nicht da“ nicht mehr „nicht da“.
    /// Mehr als [`MAX_INDEX_BYTES`] gilt nicht: jede Scherbe adressiert höchstens 4 GiB.
    pub max_index_bytes: usize,
    /// Ab dieser Größe schreibt die nächste Änderung das WAL nach Parquet um.
    pub max_wal_bytes: u64,
    /// Höchste Zeilenzahl je Paket.
    pub max_rows: usize,
    /// Ein Paket bis zu dieser Größe geht als ein Rahmen ins WAL und erst mit ihm nach Parquet, wenn
    /// gerade kein anderes geschrieben wird und das WAL Platz hat. Das ist früher dauerhaft, schreibt
    /// aber alles zweimal und nur mit einem Thread um. Sonst wird es gleich eine eigene Datei: das
    /// läuft auf allen Kernen nebeneinander.
    pub max_wal_rows: usize,
    /// Pakete mit höchstens so vielen Zeilen gehen immer ins WAL, auch nebeneinander: dort teilen sie
    /// sich einen fsync, statt dass jedes eine winzige Datei hinterlässt.
    pub always_wal_rows: usize,
    /// So viele fsyncs dürfen zugleich laufen, jeder in seiner eigenen WAL-Datei; 1 bis [`MAX_WAL_LANES`]. Mehr
    /// hilft nur, wenn mehrere Threads zugleich schreiben und die Platte parallele fsyncs kann.
    pub wal_lanes: usize,
}

/// Obergrenze für [`Config::wal_lanes`].
pub const MAX_WAL_LANES: usize = 16;

impl Default for Config {
    fn default() -> Self {
        Config {
            max_index_bytes: 1 << 30,
            max_wal_bytes: 4 << 20,
            max_rows: 65_536,
            max_wal_rows: 1_000,
            always_wal_rows: 100,
            wal_lanes: 4,
        }
    }
}

/// Eine Zeile mit Schlüssel. Der Mandant steht mit Absicht nicht hier, sondern am Aufruf.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    pub id: String,
    pub event: UsageEvent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stats {
    /// Einträge im Index, Tombstones eingeschlossen.
    pub entries: usize,
    pub index_bytes: usize,
    pub wal_bytes: u64,
}

#[derive(Debug)]
struct Segments {
    /// Erste der Dateien, in die gerade geschrieben wird, eine je Spur. Alle davor sind abgeschlossen.
    current: u64,
    /// Nach einem gescheiterten Umschreiben bleiben ältere Dateien liegen.
    first: u64,
    /// Kleinste nie vergebene Nummer. Bricht das Anlegen ab, bleiben Lücken; die Nummern kommen nicht wieder.
    next: u64,
    /// Höchste `seq` im verdichteten Stand je Mandant.
    bases: HashMap<String, u64>,
}

pub struct HotStore {
    root: PathBuf,
    cfg: Config,
    index: PointIndex,
    wal: Wal,
    /// Schreiber halten sie lesend, von der Vergabe der `seq` bis zum Index. Wer sie schreibend
    /// bekommt, weiß: jede vergebene `seq` ist dauerhaft und im Index, oder sie ist gescheitert.
    gate: RwLock<()>,
    seq: AtomicU64,
    /// Umschreiben und Verdichten laufen nie gleichzeitig.
    maintenance: Mutex<Segments>,
    ready: RwLock<HashSet<TenantId>>,
    /// Größe, mit der neue WAL-Dateien vorab belegt werden.
    prealloc: u64,
    run: u64,
    files: AtomicU64,
    /// Pakete, die gerade geschrieben werden.
    packages: AtomicUsize,
    #[cfg(feature = "experimental-storage-native-rerank")]
    texts: fusion::Texts,
    _lock: File,
}

impl fmt::Debug for HotStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "HotStore({})", self.root.display())
    }
}

fn check_key(key: &str) -> Result<()> {
    if key.is_empty() || key.len() > MAX_KEY_BYTES {
        return Err(HotError::InvalidKey);
    }
    Ok(())
}

/// Art, höchste `seq`, Pfad.
type FileEntry = (char, u64, PathBuf);
/// Verdichteter Stand je Mandant, gültige Dateien, höchste `seq` in einem Dateinamen.
type Scan = (HashMap<String, u64>, Vec<(TenantId, PathBuf)>, u64);

/// Art und höchste `seq` aus dem Dateinamen.
fn parse_name(name: &str) -> Option<(char, u64)> {
    let mut parts = name.strip_suffix(".parquet")?.split('-');
    let kind = parts.next().filter(|k| ["b", "c", "d"].contains(k))?;
    Some((kind.chars().next()?, parts.next()?.parse().ok()?))
}

/// Dateien eines Mandanten. Halbfertige gehören nicht dazu; mit `clean` werden sie
/// gelöscht, was nur geht, solange niemand schreibt.
fn list(dir: &Path, clean: bool) -> Result<Vec<FileEntry>> {
    let mut out = Vec::new();
    for e in fs::read_dir(dir)? {
        let e = e?;
        let path = e.path();
        if !e.file_type()?.is_file() {
            return Err(HotError::Symlink(path));
        }
        let name = e.file_name();
        let name = name.to_str().unwrap_or_default();
        if name.ends_with(".parquet.tmp") {
            if clean {
                fs::remove_file(&path)?;
            }
        } else {
            let known = parse_name(name).filter(|(_, seq)| *seq <= MAX_SEQ);
            let (kind, seq) = known.ok_or_else(|| HotError::Corrupt(path.clone()))?;
            out.push((kind, seq, path));
        }
    }
    Ok(out)
}

/// Löscht, was der neueste verdichtete Stand ersetzt, und gibt den Rest und dessen `seq` zurück.
fn current_files(dir: &Path, clean: bool) -> Result<(Option<u64>, Vec<FileEntry>)> {
    let files = list(dir, clean)?;
    let base = files.iter().filter(|f| f.0 == 'c').map(|f| f.1).max();
    let (old, now) = files
        .into_iter()
        .partition::<Vec<_>, _>(|(kind, seq, _)| base.is_some_and(|b| *seq < b || *seq == b && *kind != 'c'));
    for (_, _, path) in old {
        fs::remove_file(path)?;
    }
    Ok((base, now))
}

/// `<art>-<seq>-<lauf>-<nr>.parquet`. Der Lauf ist zufällig, die Nummer zählt hoch: kein Name kommt
/// zweimal vor.
fn file_name(kind: char, seq: u64, run: u64, files: &AtomicU64) -> String {
    let nr = files.fetch_add(1, Ordering::Relaxed);
    format!("{kind}-{seq:020}-{run:016x}-{nr:08}.parquet")
}

/// Schreibt die Änderungen der abgeschlossenen WAL-Dateien nach Parquet, je Mandant eine Datei mit der
/// letzten Fassung jeder Zeile, und löscht dann das WAL. Bricht das ab, wiederholt der nächste Lauf
/// alles; gleiche Zeilen mit gleicher `seq` schaden nicht.
fn write_out(root: &Path, s: &Segments, run: u64, files: &AtomicU64) -> Result<()> {
    let wal_dir = root.join(WAL_DIR);
    let mut tenants: HashMap<String, HashMap<String, (u64, Option<UsageEvent>)>> = HashMap::new();
    let done: Vec<PathBuf> = (s.first..s.current)
        .map(|nr| segment(&wal_dir, nr))
        .filter(|p| p.exists())
        .collect();
    for path in &done {
        for op in wal::read(path)? {
            if s.bases.get(&op.tenant).is_some_and(|b| op.seq <= *b) {
                continue;
            }
            let event = match op.value {
                Some(v) => Some(codec::decode(&v).ok_or_else(|| HotError::Corrupt(path.clone()))?),
                None => None,
            };
            let rows = tenants.entry(op.tenant).or_default();
            if rows.get(&op.key).is_none_or(|(seq, _)| *seq < op.seq) {
                rows.insert(op.key, (op.seq, event));
            }
        }
    }
    for (tenant, rows) in &tenants {
        let mut rows: Vec<Row> = rows
            .iter()
            .map(|(key, (seq, event))| Row {
                key,
                seq: *seq,
                event: event.as_ref(),
            })
            .collect();
        rows.sort_unstable_by_key(|r| r.seq);
        let Some(last) = rows.last() else { continue };
        let name = file_name('d', last.seq, run, files);
        table::write(&table::prepare(root, tenant)?, &name, tenant, &rows)?;
    }
    for path in &done {
        fs::remove_file(path)?;
    }
    if !done.is_empty() {
        File::open(&wal_dir)?.sync_all()?;
    }
    Ok(())
}

fn segment(dir: &Path, nr: u64) -> PathBuf {
    dir.join(format!("{nr:020}.wal"))
}

/// Name einer WAL-Datei, bevor sie ein Segment ist. Beim Öffnen wird jede Datei mit dieser Endung gelöscht.
const SPARE_EXT: &str = "spare";

/// So viele Nullen belegt jede neue WAL-Datei vorab: ihr Anteil an `max_wal_bytes`, nicht unter 64 KiB (sonst wüchse
/// sie gleich wieder), alle zusammen nicht über 16 MiB.
fn prealloc_size(cfg: &Config) -> u64 {
    (cfg.max_wal_bytes.min(16 << 20) / cfg.wal_lanes as u64).max(64 << 10)
}

/// Räumt eine halb fertige WAL-Datei weg, auch wenn der Aufrufer vorher aussteigt.
struct Spare(PathBuf);

impl Drop for Spare {
    fn drop(&mut self) {
        // Nach `install` gibt es sie unter diesem Namen nicht mehr.
        let _ = fs::remove_file(&self.0);
    }
}

/// Legt `<dir>/next-<lane>.spare` an, füllt sie mit `size` Nullen und synct sie samt Größe. Danach überschreibt jeder
/// Rahmen schon belegte Blöcke: `fdatasync` muss weder eine neue Größe noch neue Blöcke festhalten. Das Füllen
/// dauert Millisekunden; deshalb nie unter einer Sperre, die Schreiber aufhält.
fn allocate(dir: &Path, lane: usize, size: u64) -> io::Result<(File, Spare)> {
    let path = dir.join(format!("next-{lane}")).with_extension(SPARE_EXT);
    let open = || File::options().write(true).create_new(true).open(&path);
    let file = match open() {
        // Ein Rest eines Abbruchs oder ein untergeschobener Link: der Name gehört uns, weg damit.
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            fs::remove_file(&path)?;
            open()?
        }
        r => r?,
    };
    let spare = Spare(path);
    let zeros = vec![0u8; 256 << 10];
    let mut at = 0;
    while at < size {
        let n = (size - at).min(zeros.len() as u64) as usize;
        file.write_all_at(&zeros[..n], at)?;
        at += n as u64;
    }
    file.sync_all()?;
    Ok((file, spare))
}

/// Eine belegte Datei je Spur.
fn allocate_all(dir: &Path, lanes: usize, size: u64) -> io::Result<Vec<(File, Spare)>> {
    (0..lanes).map(|lane| allocate(dir, lane, size)).collect()
}

/// Name eines neuen Segments, unter dem noch nichts liegt.
fn vacant(dir: &Path, nr: u64) -> Result<PathBuf> {
    let to = segment(dir, nr);
    if fs::symlink_metadata(&to).is_ok() {
        return Err(io::Error::from(io::ErrorKind::AlreadyExists).into());
    }
    Ok(to)
}

/// Macht aus belegten Dateien die Segmente ab `first`. Unter seinem Namen ist jedes erst sichtbar, wenn es fertig ist.
fn install(dir: &Path, first: u64, ready: Vec<(File, Spare)>) -> Result<Vec<File>> {
    let mut files = Vec::with_capacity(ready.len());
    for (nr, (file, spare)) in (first..).zip(ready) {
        fs::rename(&spare.0, vacant(dir, nr)?)?;
        files.push(file);
    }
    File::open(dir)?.sync_all()?;
    Ok(files)
}

/// Segmente `first..first + lanes`.
fn new_segments(dir: &Path, first: u64, lanes: usize, size: u64) -> Result<Vec<File>> {
    match allocate_all(dir, lanes, size) {
        Ok(ready) => install(dir, first, ready),
        // Auf einer vollen Platte lieber Dateien, die wachsen, als gar keine.
        Err(e) if matches!(e.kind(), io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded) => {
            let mut files = Vec::with_capacity(lanes);
            for nr in first..first + lanes as u64 {
                files.push(File::options().write(true).create_new(true).open(vacant(dir, nr)?)?);
            }
            File::open(dir)?.sync_all()?;
            Ok(files)
        }
        Err(e) => Err(e.into()),
    }
}

impl HotStore {
    /// Öffnet das Ziel und baut den Index aus den Parquet-Dateien und dem WAL auf.
    pub fn open(root: &Path, cfg: Config) -> Result<HotStore> {
        let cfg = Config {
            max_index_bytes: cfg.max_index_bytes.min(MAX_INDEX_BYTES),
            wal_lanes: cfg.wal_lanes.clamp(1, MAX_WAL_LANES),
            ..cfg
        };
        fs::create_dir_all(root)?;
        let root = root.canonicalize()?;
        let lock_path = root.join(".lock");
        let lock = match File::options().write(true).create_new(true).open(&lock_path) {
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                table::regular(&lock_path)?;
                File::options().write(true).open(&lock_path)?
            }
            r => r?,
        };
        lock.try_lock().map_err(|e| match e {
            TryLockError::WouldBlock => HotError::Locked,
            TryLockError::Error(e) => e.into(),
        })?;
        let wal_dir = root.join(WAL_DIR);
        fs::create_dir_all(&wal_dir)?;
        if !fs::symlink_metadata(&wal_dir)?.is_dir() {
            return Err(HotError::Symlink(wal_dir));
        }
        File::open(&root)?.sync_all()?;
        // Wir halten die Sperre: eine halb belegte Datei aus einem Abbruch gehört niemandem mehr.
        for e in fs::read_dir(&wal_dir)? {
            let p = e?.path();
            if p.extension().is_some_and(|x| x == SPARE_EXT) {
                fs::remove_file(p)?;
            }
        }

        let index = PointIndex::new();
        let (bases, files, mut top) = Self::scan(&root)?;
        let (next, seen) = (AtomicUsize::new(0), AtomicU64::new(0));
        std::thread::scope(|s| {
            let work = || -> Result<()> {
                while let Some((tenant, path)) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                    table::read(path, tenant, |r| {
                        seen.fetch_max(r.seq, Ordering::Relaxed);
                        let value = match r.event {
                            Some(e) => Some(codec::encode(e).ok_or_else(|| HotError::Corrupt(path.clone()))?),
                            None => None,
                        };
                        if check_key(r.key).is_err() || r.seq > MAX_SEQ {
                            return Err(HotError::Corrupt(path.clone()));
                        }
                        let bytes = cost(r.key.len(), value.as_ref().map_or(0, Vec::len));
                        if !index.reserve(bytes, cfg.max_index_bytes) {
                            return Err(HotError::IndexFull);
                        }
                        index.apply(tenant.as_str(), r.key, r.seq, value.as_deref());
                        Ok(())
                    })?;
                }
                Ok(())
            };
            let n = std::thread::available_parallelism().map_or(1, |n| n.get());
            let threads: Vec<_> = (0..n.min(files.len())).map(|_| s.spawn(work)).collect();
            threads.into_iter().try_for_each(|t| {
                t.join()
                    .unwrap_or_else(|_| Err(io::Error::other("Lese-Thread abgestürzt").into()))
            })
        })?;
        top = top.max(seen.into_inner());

        let mut old: Vec<u64> = Vec::new();
        for e in fs::read_dir(&wal_dir)? {
            let p = e?.path();
            let nr = p
                .file_name()
                .and_then(|n| n.to_str()?.strip_suffix(".wal")?.parse().ok());
            old.push(nr.filter(|n| *n <= MAX_SEQ).ok_or(HotError::Corrupt(p))?);
        }
        old.sort_unstable();
        for nr in &old {
            let path = segment(&wal_dir, *nr);
            for op in wal::read(&path)? {
                top = top.max(op.seq);
                if bases.get(&op.tenant).is_some_and(|b| op.seq <= *b) {
                    continue;
                }
                let value = op.value.as_deref();
                // Dieselben Regeln wie beim Schreiben: sonst stünde gleich etwas in Parquet, das das nächste Öffnen ablehnt.
                let bad = TenantId::new(&op.tenant).is_err() || check_key(&op.key).is_err() || op.seq > MAX_SEQ;
                if bad || value.is_some_and(|v| codec::decode(v).is_none()) {
                    return Err(HotError::Corrupt(path));
                }
                let bytes = cost(op.key.len(), value.map_or(0, <[u8]>::len));
                if !index.reserve(bytes, cfg.max_index_bytes) {
                    return Err(HotError::IndexFull);
                }
                index.apply(&op.tenant, &op.key, op.seq, value);
            }
        }
        let current = old.last().map_or(0, |n| n + 1);
        let segments = Segments {
            current,
            next: current + cfg.wal_lanes as u64,
            first: old.first().copied().unwrap_or(current),
            bases,
        };
        let run = RandomState::new().hash_one(std::process::id());
        // Erst umschreiben, dann neue Dateien: so liegen nie zwei Generationen mit abgerissenem Ende da.
        let files = AtomicU64::new(0);
        write_out(&root, &segments, run, &files)?;
        let prealloc = prealloc_size(&cfg);
        Ok(HotStore {
            wal: Wal::new(new_segments(&wal_dir, current, cfg.wal_lanes, prealloc)?),
            root,
            cfg,
            index,
            gate: RwLock::new(()),
            seq: AtomicU64::new(top),
            maintenance: Mutex::new(Segments {
                first: current,
                ..segments
            }),
            ready: RwLock::default(),
            prealloc,
            run,
            files,
            packages: AtomicUsize::new(0),
            #[cfg(feature = "experimental-storage-native-rerank")]
            texts: fusion::Texts::default(),
            _lock: lock,
        })
    }

    /// Alle gültigen Dateien. Was ein verdichteter Stand ersetzt, wird gelöscht: das Löschen kann ein
    /// Absturz unterbrochen haben.
    fn scan(root: &Path) -> Result<Scan> {
        let (mut bases, mut files, mut top) = (HashMap::new(), Vec::new(), 0);
        for e in fs::read_dir(root)? {
            let e = e?;
            let name = e.file_name();
            let Some(tenant) = name.to_str().and_then(|n| TenantId::new(n).ok()) else {
                continue;
            };
            let dir = e.path().join(TABLE_DIR);
            for p in [e.path(), dir.clone()] {
                if fs::symlink_metadata(&p).is_ok_and(|m| m.is_symlink()) {
                    return Err(HotError::Symlink(p));
                }
            }
            if !dir.is_dir() {
                continue;
            }
            let (base, found) = current_files(&dir, true)?;
            top = found.iter().map(|f| f.1).fold(top, u64::max);
            files.extend(found.into_iter().map(|f| (tenant.clone(), f.2)));
            if let Some(b) = base {
                bases.insert(tenant.as_str().to_owned(), b);
            }
        }
        Ok((bases, files, top))
    }

    fn enter(&self) -> RwLockReadGuard<'_, ()> {
        self.gate.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn segments(&self) -> MutexGuard<'_, Segments> {
        self.maintenance.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Die neueste Fassung der Zeile, oder `None`, wenn es sie nicht gibt oder sie gelöscht ist.
    pub fn get(&self, tenant: &TenantId, key: &str) -> Option<UsageEvent> {
        self.index.get(tenant.as_str(), key, codec::decode).flatten()
    }

    /// Wie [`HotStore::get`] für viele Schlüssel, in ihrer Reihenfolge. Kein gemeinsamer Zeitpunkt:
    /// zwischen zwei Zeilen kann ein Schreiber fertig werden.
    pub fn get_many<K: AsRef<str>>(&self, tenant: &TenantId, keys: &[K]) -> Vec<Option<UsageEvent>> {
        keys.iter().map(|k| self.get(tenant, k.as_ref())).collect()
    }

    /// Legt eine Zeile an oder ersetzt sie ganz. Nach der Rückkehr ist sie dauerhaft und sichtbar.
    pub fn put(&self, tenant: &TenantId, key: &str, event: &UsageEvent) -> Result<()> {
        check_key(key)?;
        let value = codec::encode(event).ok_or(HotError::TooLarge)?;
        self.change(tenant, key, Some(&value), self.cfg.max_index_bytes)
            .map(drop)
    }

    /// Löscht eine Zeile. `false`, wenn es sie nicht gab; dann wird auch nichts geschrieben.
    pub fn delete(&self, tenant: &TenantId, key: &str) -> Result<bool> {
        check_key(key)?;
        if self.index.get(tenant.as_str(), key, |_| ()).is_none() {
            return Ok(false);
        }
        // Löschen gibt Speicher frei und darf deshalb nicht am Budget scheitern.
        self.change(tenant, key, None, usize::MAX)?;
        Ok(true)
    }

    fn change(&self, tenant: &TenantId, key: &str, value: Option<&[u8]>, max: usize) -> Result<u64> {
        let seq = {
            let _in = self.enter();
            self.table_dir(tenant)?;
            let bytes = cost(key.len(), value.map_or(0, <[u8]>::len));
            if !self.index.reserve(bytes, max) {
                return Err(HotError::IndexFull);
            }
            let seq = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
            if let Err(e) = self.wal.append(tenant.as_str(), [(key, seq, value)].into_iter()) {
                self.index.release(bytes);
                return Err(e);
            }
            self.index.apply(tenant.as_str(), key, seq, value);
            seq
        };
        #[cfg(feature = "experimental-storage-native-rerank")]
        self.forget_older_texts(tenant, [(key, seq)].into_iter());
        self.maintain();
        Ok(seq)
    }

    /// Schreibt ein voll gewordenes WAL um. Den Aufrufer, der die Grenze überschreitet, kostet das Zeit;
    /// alle anderen schreiben in die neue Datei weiter.
    fn maintain(&self) {
        if self.wal.bytes() >= self.cfg.max_wal_bytes {
            if let Ok(mut s) = self.maintenance.try_lock() {
                // Die Änderungen selbst sind schon dauerhaft. Scheitert das Umschreiben, bleibt das WAL
                // liegen, und der nächste Versuch oder `flush` holt es nach.
                let _ = self.rotate(&mut s);
            }
        }
    }

    /// Legt viele Zeilen an oder ersetzt sie, ganz oder gar nicht dauerhaft. Bei doppelten Schlüsseln
    /// gilt der letzte. Im Index erscheinen sie Zeile für Zeile, nicht in einem Schritt.
    pub fn put_batch(&self, tenant: &TenantId, records: &[Record]) -> Result<()> {
        if records.is_empty() {
            return Err(HotError::EmptyBatch);
        }
        if records.len() > self.cfg.max_rows {
            return Err(HotError::TooLarge);
        }
        let mut values = Vec::with_capacity(records.len());
        let mut bytes = 0;
        for r in records {
            check_key(&r.id)?;
            let v = codec::encode(&r.event).ok_or(HotError::TooLarge)?;
            bytes += cost(r.id.len(), v.len());
            values.push(v);
        }
        let gate = self.enter();
        let dir = self.table_dir(tenant)?;
        // Das WAL entscheidet, ob der Speicher noch schreiben darf, auch für Pakete.
        if self.wal.failed() {
            return Err(HotError::WalFailed);
        }
        if !self.index.reserve(bytes, self.cfg.max_index_bytes) {
            return Err(HotError::IndexFull);
        }
        let n = records.len() as u64;
        let first = self.seq.fetch_add(n, Ordering::Relaxed) + 1;
        let rows: Vec<Row> = (first..)
            .zip(records)
            .map(|(seq, r)| Row {
                key: &r.id,
                seq,
                event: Some(&r.event),
            })
            .collect();
        let alone = self.packages.fetch_add(1, Ordering::Relaxed) == 0;
        let small = rows.len() <= self.cfg.max_wal_rows;
        let tiny = rows.len() <= self.cfg.always_wal_rows;
        let written = if tiny || (small && alone && self.wal.bytes() < self.cfg.max_wal_bytes) {
            let changes = rows.iter().zip(&values).map(|(r, v)| (r.key, r.seq, Some(&v[..])));
            self.wal.append(tenant.as_str(), changes)
        } else {
            let name = file_name('b', first + n - 1, self.run, &self.files);
            table::write(&dir, &name, tenant.as_str(), &rows)
        };
        self.packages.fetch_sub(1, Ordering::Relaxed);
        if let Err(e) = written {
            self.index.release(bytes);
            self.ready
                .write()
                .unwrap_or_else(PoisonError::into_inner)
                .remove(tenant);
            return Err(e);
        }
        for (r, v) in rows.iter().zip(&values) {
            self.index.apply(tenant.as_str(), r.key, r.seq, Some(v));
        }
        #[cfg(feature = "experimental-storage-native-rerank")]
        self.forget_older_texts(tenant, rows.iter().map(|r| (r.key, r.seq)));
        drop(gate);
        self.maintain();
        Ok(())
    }

    fn table_dir(&self, tenant: &TenantId) -> Result<PathBuf> {
        let known = self
            .ready
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .contains(tenant);
        if known && table::exists(&self.root, tenant.as_str())? {
            return Ok(self.root.join(tenant.as_str()).join(TABLE_DIR));
        }
        let dir = table::prepare(&self.root, tenant.as_str())?;
        self.ready
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(tenant.clone());
        Ok(dir)
    }

    /// Schreibt alle Änderungen aus dem WAL nach Parquet. Danach sehen Auswertungen jede
    /// Änderung, die vor dem Aufruf bestätigt war.
    pub fn flush(&self) -> Result<()> {
        self.rotate(&mut self.segments()).map(drop)
    }

    /// Wie [`HotStore::flush`]. Liefert die höchste `seq`, die jetzt sicher in Parquet steht.
    fn rotate(&self, s: &mut Segments) -> Result<u64> {
        let wal_dir = self.root.join(WAL_DIR);
        // Die nächsten Dateien entstehen vor der Sperre: unter ihr stünden alle Schreiber. Ein Fehler hier zählt
        // nicht, `new_segments` unter der Sperre versucht es noch einmal und meldet ihn dann.
        let lanes = self.cfg.wal_lanes;
        let mut ready = if self.wal.bytes() > 0 {
            allocate_all(&wal_dir, lanes, self.prealloc).ok()
        } else {
            None
        };
        let seq = {
            let _alone = self.gate.write().unwrap_or_else(PoisonError::into_inner);
            if self.wal.failed() {
                return Err(HotError::WalFailed);
            }
            if self.wal.bytes() > 0 {
                let first = s.next;
                s.next += lanes as u64;
                let files = match ready.take() {
                    Some(ready) => install(&wal_dir, first, ready)?,
                    None => new_segments(&wal_dir, first, lanes, self.prealloc)?,
                };
                self.wal.switch(files);
                s.current = first;
            }
            self.seq.load(Ordering::Relaxed)
        };
        write_out(&self.root, s, self.run, &self.files)?;
        s.first = s.current;
        Ok(seq)
    }

    /// Schreibt den lebenden Stand eines Mandanten in eine Datei und löscht alle, die sie ersetzt.
    /// Tombstones verschwinden dabei. Auswertungen, die vorher geöffnet wurden, müssen neu öffnen.
    pub fn compact(&self, tenant: &TenantId) -> Result<()> {
        let mut s = self.segments();
        let seq = self.rotate(&mut s)?;
        let dir = self.root.join(tenant.as_str()).join(TABLE_DIR);
        if !table::exists(&self.root, tenant.as_str())? || s.bases.get(tenant.as_str()) == Some(&seq) {
            return Ok(());
        }
        let mut live = Vec::new();
        let mut damaged = false;
        // Auch Zeilen, die nach `seq` geändert wurden: ihre alte Fassung ist im Index schon weg, und
        // die neue steht vielleicht erst im WAL.
        self.index.live(tenant.as_str(), |key, seq, value| {
            match (std::str::from_utf8(key), codec::decode(value)) {
                (Ok(k), Some(e)) => live.push((k.to_owned(), seq, e)),
                _ => damaged = true,
            }
        });
        if damaged {
            return Err(HotError::Corrupt(dir));
        }
        // Nach Zeit sortiert kann ein Zeitfilter ganze Blöcke überspringen.
        live.sort_unstable_by(|a, b| (a.2.ts_ms, &a.0).cmp(&(b.2.ts_ms, &b.0)));
        let rows: Vec<Row> = live
            .iter()
            .map(|(key, seq, e)| Row {
                key,
                seq: *seq,
                event: Some(e),
            })
            .collect();
        // Noch einmal, denn das Sammeln dauert: durch einen Link gingen Schreiben und Löschen zum Nachbarn.
        table::exists(&self.root, tenant.as_str())?;
        table::write(
            &dir,
            &file_name('c', seq, self.run, &self.files),
            tenant.as_str(),
            &rows,
        )?;
        s.bases.insert(tenant.as_str().to_owned(), seq);
        self.index.drop_tombstones(tenant.as_str(), seq);
        current_files(&dir, false)?;
        Ok(())
    }

    pub fn stats(&self) -> Stats {
        Stats {
            entries: self.index.len(),
            index_bytes: self.index.used(),
            wal_bytes: self.wal.bytes(),
        }
    }
}
