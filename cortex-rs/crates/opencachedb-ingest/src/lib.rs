//! openCacheDB: `usage_events` aufnehmen, sofort lesbar machen und im Hintergrund verdichten.
//!
//! ```text
//! submit ─► Spalten ─► WAL, ein fsync je Gruppe ─► Hot-Tier (Speicher) ─► bestätigt
//!                                                       │ Segment voll oder alt
//!                                                       ▼
//!            <ziel>/<tenant_id>/usage_events/s<lo>-<hi>.parquet   sortiert, Zstd, Row-Group-Statistik
//!                                                       │ Hintergrund
//!                                                       ▼ wenige große Dateien
//! ```
//!
//! **Mandanten.** Ein Paket gehört genau einem [`TenantId`]; die Zeilen selbst haben kein Feld
//! dafür, ein gemischtes Paket lässt sich also nicht ausdrücken. Das WAL teilen sich alle Mandanten,
//! jeder Rahmen trägt genau einen. Parquet-Dateien liegen je Mandant in einem eigenen Verzeichnis.
//!
//! **Lesen ohne Warten.** [`Ingestor::snapshot`] lädt einen atomar ausgetauschten Stand. Andere
//! Prozesse lesen WAL und Dateien; Regeln dafür stehen in [`mod@wal`] und [`mod@files`].
//!
//! **Bestätigt heißt dauerhaft und sichtbar.** [`Ticket::wait`] kehrt nach dem fsync des WAL zurück, und
//! dann enthält jeder neue Snapshot das Paket. Über mehrere Pakete hinweg gibt es keine Transaktion.
//!
//! **Backpressure.** Höchstens [`Config::queue_batches`] Pakete sind angenommen und noch nicht
//! dauerhaft. Kommt das Schreiben der Parquet-Dateien nicht nach, stauen sich auch die Bestätigungen.

#![forbid(unsafe_code)]
#![warn(missing_debug_implementations)]

mod columns;
mod engine;
mod files;
mod scan;
mod table;
mod wal;

pub use engine::{Hot, Snapshot};
pub use files::DataFile;
pub use scan::{Filter, Metric, Scan, Zone};
pub use table::{EventKind, UsageEvent, MAX_HASH_BYTES, ROW_GROUP_ROWS};
pub use wal::{Recovery, WAL_DIR};

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use arc_swap::{ArcSwap, ArcSwapOption};
use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use crossbeam_channel::{bounded, unbounded, Receiver, Sender, TryRecvError};

use engine::{Committer, Compact, Compactor, Flusher, Job, Merging, Sealed, Shared};
use scan::Cache;
use wal::{Frame, Kind, Wal};

/// Längere Zeiten in [`Config`] heißen "nie". Weit genug weg, und `Instant` läuft damit nicht über.
const NEVER: Duration = Duration::from_secs(10 * 365 * 86_400);

/// Verzeichnis der Tabelle unter dem Mandanten.
pub const TABLE_DIR: &str = "usage_events";

#[derive(Debug)]
pub enum IngestError {
    /// `tenant_id` fehlt oder enthält unzulässige Zeichen.
    InvalidTenant,
    /// Ein Wert in [`Config`] ist 0 oder so groß, dass eine Textspalte 2 GiB überschreiten könnte.
    InvalidConfig,
    EmptyBatch,
    /// Mehr Zeilen als `max_rows` oder ein `query_hash` über [`MAX_HASH_BYTES`].
    TooLarge,
    /// Der Puffer ist voll (nur [`Ingestor::try_submit`]).
    Full,
    /// Neuer Mandant, aber [`Config::max_tenants`] gibt es schon.
    TooManyTenants,
    /// Kein echtes Verzeichnis oder keine normale Datei, etwa ein Link zu einem fremden Mandanten.
    Symlink(PathBuf),
    /// Ein anderer Prozess schreibt schon in dieses Ziel.
    Locked,
    /// Spalten passen nicht zu [`schema`], oder `event` ist nicht `query`, `recall` oder `credit`.
    Schema,
    /// Inhalt passt nicht zur Prüfsumme, zum Format oder zum Mandanten.
    Corrupt(PathBuf),
    /// Der Schreiber hat nach einem Fehler aufgehört ([`Ingestor::background_error`]); ob das Paket
    /// dauerhaft ist, ist unbekannt. Neu öffnen.
    WorkerLost,
    Parquet(parquet::errors::ParquetError),
    Io(io::Error),
}

impl fmt::Display for IngestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTenant => write!(f, "tenant_id fehlt oder ist unzulässig"),
            Self::InvalidConfig => write!(f, "ein Wert in Config ist 0 oder zu groß"),
            Self::EmptyBatch => write!(f, "leeres Paket"),
            Self::TooLarge => write!(f, "Paket hat zu viele Zeilen oder einen zu langen query_hash"),
            Self::Full => write!(f, "Puffer voll"),
            Self::TooManyTenants => write!(f, "zu viele Mandanten"),
            Self::Symlink(p) => write!(f, "Link oder Sonderdatei: {}", p.display()),
            Self::Locked => write!(f, "ein anderer Prozess schreibt schon in dieses Ziel"),
            Self::Schema => write!(f, "Spalten passen nicht zu usage_events"),
            Self::Corrupt(p) => write!(f, "beschädigt oder fremd: {}", p.display()),
            Self::WorkerLost => write!(f, "Schreiber hat nach einem Fehler aufgehört"),
            Self::Parquet(e) => write!(f, "Parquet: {e}"),
            Self::Io(e) => write!(f, "E/A-Fehler: {e}"),
        }
    }
}

impl std::error::Error for IngestError {}

impl From<io::Error> for IngestError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<parquet::errors::ParquetError> for IngestError {
    fn from(e: parquet::errors::ParquetError) -> Self {
        Self::Parquet(e)
    }
}
impl From<arrow_schema::ArrowError> for IngestError {
    fn from(e: arrow_schema::ArrowError) -> Self {
        Self::Parquet(e.into())
    }
}

pub type Result<T> = std::result::Result<T, IngestError>;

/// Geprüfter Mandantenname. Es gelten die Regeln von [`cortex_store::tenant_dir`]: 1 bis 128
/// Zeichen aus `A-Z a-z 0-9 - _ .`, nicht mit `.` beginnend. Damit ist er genau ein Pfadteil.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TenantId(Arc<str>);

impl TenantId {
    pub fn new(id: &str) -> Result<TenantId> {
        cortex_store::tenant_dir(Path::new(""), id).map_err(|_| IngestError::InvalidTenant)?;
        Ok(TenantId(id.into()))
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Prüft eine `usage_events`-Datei von außerhalb (z. B. aus einem Backup): ihr Name trägt einen Bereich,
/// sie ist ganz lesbar, und jede Zeile gehört `tenant`. Liefert die Zeilenzahl.
pub fn check_file(path: &Path, tenant: &TenantId) -> Result<usize> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    if files::range(name).is_none() {
        return Err(IngestError::Corrupt(path.to_owned()));
    }
    Ok(table::read(path, tenant.as_str())?
        .iter()
        .map(RecordBatch::num_rows)
        .sum())
}

/// Spalten, wie [`Ingestor::submit_columns`] sie erwartet und [`Snapshot::hot`] sie liefert.
pub fn schema() -> SchemaRef {
    table::SCHEMA.clone()
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Angenommene, noch nicht dauerhafte Pakete, bevor `submit` wartet.
    pub queue_batches: usize,
    /// Höchste Zeilenzahl je Paket.
    pub max_rows: usize,
    /// So lange wartet ein fsync höchstens auf Pakete anderer Schreiber. Er wartet nur, wenn welche unterwegs
    /// sind. 0, die Vorgabe, heißt: sofort schreiben, was da ist. Was während eines fsyncs ankommt, teilt sich
    /// ohnehin den nächsten; ein Fenster war in keiner Messung schneller (`tools/opencachedb/bench/README.md`).
    pub commit_window: Duration,
    /// Höchste Zahl Pakete je fsync.
    pub commit_batches: usize,
    /// Größe eines WAL-Segments. Ist es voll, wird es als Parquet geschrieben. Höchstens fünf Segmente
    /// liegen gleichzeitig im Speicher.
    pub segment_bytes: u64,
    /// Spätestens nach dieser Zeit wird ein Segment mit Inhalt als Parquet geschrieben.
    pub flush_interval: Duration,
    /// Threads, die ein Segment als Parquet schreiben, je Mandant einer zur Zeit. Halten sie nicht mit, stauen
    /// sich die Bestätigungen.
    pub flush_threads: usize,
    /// So viele kleine Dateien müssen zusammenkommen, bevor verdichtet wird.
    pub compact_files: usize,
    /// Höchste Zeilenzahl einer verdichteten Datei. Beim Verdichten liegt sie ganz im Speicher.
    pub max_file_rows: usize,
    /// Längste Zeitspanne (`ts_ms`) einer verdichteten Datei: so viel länger als verlangt kann eine Zeile
    /// [`Ingestor::expire`] überleben.
    pub max_file_span: Duration,
    /// So lange bleiben ersetzte Dateien liegen, für Leser mit älterem Stand.
    pub delete_grace: Duration,
    /// Entpackte Blöcke, die [`Ingestor::scan`] für alle Mandanten zusammen behält. 0 schaltet das ab.
    pub block_cache_bytes: usize,
    /// So viele Mandanten bekommen einen Platz im Speicher. Schon vorhandene werden beim Öffnen immer geladen,
    /// neue darüber hinaus abgewiesen. Gelöschte zählen nicht mehr mit. Kommen mehrere neue gleichzeitig, können
    /// es um höchstens `queue_batches` mehr werden.
    pub max_tenants: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            queue_batches: 64,
            max_rows: 65_536,
            commit_window: Duration::ZERO,
            commit_batches: 256,
            segment_bytes: 16 << 20,
            flush_interval: Duration::from_secs(5),
            flush_threads: 2,
            compact_files: 4,
            max_file_rows: 1 << 20,
            max_file_span: Duration::from_secs(24 * 3600),
            delete_grace: Duration::from_secs(10),
            block_cache_bytes: 64 << 20,
            max_tenants: 65_536,
        }
    }
}

impl Config {
    /// Arrow zählt Textspalten mit `i32`. Passt ein Segment oder eine Datei nicht hinein, ließe sie sich nie
    /// schreiben, und das hielte alle Mandanten auf.
    fn valid(&self) -> bool {
        let sizes = [
            self.queue_batches,
            self.max_rows,
            self.commit_batches,
            self.flush_threads,
            self.compact_files,
            self.max_file_rows,
            self.max_tenants,
        ];
        let text = |rows: usize| rows.saturating_mul(MAX_HASH_BYTES) as u64;
        // Ein Segment ist erst nach der Gruppe voll, die es überschreitet.
        let group = text(self.queue_batches.saturating_mul(self.max_rows));
        let largest = self.segment_bytes.saturating_add(group).max(text(self.max_file_rows));
        !sizes.contains(&0) && self.segment_bytes > 0 && largest <= i32::MAX as u64
    }
}

/// Ein dauerhaft geschriebenes Paket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Commit {
    /// WAL-Segment, in dem es steht.
    pub segment: u64,
    pub rows: usize,
}

/// Quittung für ein angenommenes Paket. Angenommen heißt noch nicht geschrieben.
#[must_use = "erst wait() sagt, ob das Paket geschrieben wurde"]
#[derive(Debug)]
pub struct Ticket(Receiver<Result<Commit>>);

impl Ticket {
    /// Wartet, bis das Paket dauerhaft und sichtbar ist.
    pub fn wait(self) -> Result<Commit> {
        self.0.recv().unwrap_or(Err(IngestError::WorkerLost))
    }
}

/// Abgewiesenes Paket samt Zeilen, damit der Aufrufer es erneut versuchen kann.
#[derive(Debug)]
pub struct Rejected {
    pub error: IngestError,
    pub events: Vec<UsageEvent>,
}

/// Nimmt Pakete aus beliebig vielen Threads an. Je Ziel darf es nur einen geben.
///
/// Beim Drop werden alle angenommenen Pakete noch dauerhaft. Was dann noch nicht in Parquet steht,
/// bleibt im WAL: lesbar für andere Prozesse, und das nächste [`Ingestor::open`] macht weiter.
pub struct Ingestor {
    shared: Arc<Shared>,
    jobs: Option<Sender<Job>>,
    /// Freie Plätze im Puffer.
    permits: Receiver<()>,
    compact: Option<Sender<Compact>>,
    threads: Vec<JoinHandle<()>>,
    recovery: Option<Recovery>,
}

impl fmt::Debug for Ingestor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ingestor")
            .field("shared", &self.shared)
            .finish_non_exhaustive()
    }
}

impl Ingestor {
    /// Öffnet das Ziel und liest nach, was ein früherer Lauf im WAL hinterlassen hat.
    pub fn open(root: &Path, mut cfg: Config) -> Result<Ingestor> {
        if !cfg.valid() {
            return Err(IngestError::InvalidConfig);
        }
        cfg.flush_interval = cfg.flush_interval.min(NEVER);
        cfg.delete_grace = cfg.delete_grace.min(NEVER);
        fs::create_dir_all(root)?;
        let root = root.canonicalize()?;
        let lock = wal::lock(&root)?;

        let (mut tenants, mut replaced) = (HashMap::new(), Vec::new());
        for e in fs::read_dir(&root)? {
            let name = e?.file_name();
            let Some(tenant) = name.to_str().and_then(|n| TenantId::new(n).ok()) else {
                continue;
            };
            files::refuse_symlinks(&root, &tenant)?;
            if !root.join(tenant.as_str()).is_dir() {
                continue;
            }
            let (files, old) = files::scan(&root, &tenant)?;
            replaced.extend(old);
            tenants.insert(tenant, Snapshot { hot: Vec::new(), files });
        }
        let covered = |s: &Snapshot| s.files.last().map_or(0, |f| f.hi);
        let floor = tenants.values().map(covered).max().unwrap_or(0);
        let (wal, segments, recovery) = Wal::open(&root, lock, cfg.segment_bytes, floor)?;
        let mut old = Vec::with_capacity(segments.len());
        for (nr, frames) in segments {
            let mut seal = Sealed {
                nr,
                ..Sealed::default()
            };
            for f in frames {
                let s = tenants.entry(f.tenant.clone()).or_default();
                match f.kind {
                    Kind::Erase => {
                        s.hot.clear();
                        s.files.retain(|d| d.lo >= nr);
                        seal.erased.push(f.tenant);
                    }
                    // Absturz zwischen Parquet-Datei und Löschen des Segments: nicht doppelt zählen.
                    _ if nr <= covered(s) => {}
                    _ => s.push(nr, f.batch)?,
                }
            }
            old.push(seal);
        }

        let tainted = old.iter().filter(|s| !s.erased.is_empty()).map(|s| s.nr).max();
        tenants.retain(|_, s| !s.hot.is_empty() || !s.files.is_empty());

        let shared = Arc::new(Shared {
            root,
            cfg,
            cache: Cache::new(cfg.block_cache_bytes),
            tenants: ArcSwap::from_pointee(
                tenants
                    .into_iter()
                    .map(|(t, s)| (t, Arc::new(ArcSwap::from_pointee(s))))
                    .collect(),
            ),
            error: ArcSwapOption::empty(),
            fatal: ArcSwapOption::empty(),
            merging: Merging::default(),
            stop: AtomicBool::new(false),
        });
        let (permit_back, permits) = bounded(cfg.queue_batches);
        for _ in 0..cfg.queue_batches {
            permit_back.send(()).expect("Empfänger ist da");
        }
        // Begrenzt durch die Plätze. Selbst begrenzt dürfte sie nicht sein: viele `flush` und `erase` zugleich füllten
        // sie, und `try_submit` müsste warten.
        let (jobs, job_queue) = unbounded();
        let (seal, sealed) = bounded(2);
        // So viele Segmente, wie zugleich leben können, außer dem aktiven: unter Dauerlast muss keines neu
        // belegt werden. Neu belegen hält alle Schreiber an.
        let spares = bounded(4);
        let (compact, todo) = unbounded();
        let _ = compact.send(Compact::Replaced(replaced));
        let flusher = Flusher {
            shared: shared.clone(),
            wal_dir: wal.dir().to_owned(),
            sealed,
            spares: spares.clone(),
            compact: compact.clone(),
        };
        let committer = Committer {
            shared: shared.clone(),
            wal,
            jobs: job_queue,
            permits: permit_back,
            sealed: seal,
            spares: spares.1,
            tainted: tainted.unwrap_or(0),
        };
        let compactor = Compactor {
            shared: shared.clone(),
            todo,
        };
        let mut ingestor = Ingestor {
            shared,
            jobs: Some(jobs),
            permits,
            compact: Some(compact),
            threads: Vec::with_capacity(3),
            recovery,
        };
        let thread = |name: &str| std::thread::Builder::new().name(format!("ocdb-{name}"));
        ingestor.threads.push(thread("commit").spawn(move || committer.run())?);
        ingestor.threads.push(thread("flush").spawn(move || flusher.run(old))?);
        ingestor.threads.push(thread("compact").spawn(move || compactor.run())?);
        Ok(ingestor)
    }

    fn check(&self, events: &[UsageEvent]) -> Result<()> {
        if events.is_empty() {
            return Err(IngestError::EmptyBatch);
        }
        let long = |e: &UsageEvent| e.query_hash.as_ref().is_some_and(|h| h.len() > MAX_HASH_BYTES);
        if events.len() > self.shared.cfg.max_rows || events.iter().any(long) {
            return Err(IngestError::TooLarge);
        }
        Ok(())
    }

    /// Der Aufrufer hat einen Platz aus `permits`.
    fn send(&self, tenant: &TenantId, rows: Result<RecordBatch>) -> Result<Ticket> {
        let encoded = rows.and_then(|rows| {
            let body = columns::encode(&rows).ok_or(IngestError::TooLarge)?;
            // Die Länge steht im Rahmen als u32.
            let small = body.iter().map(|b| b.len()).sum::<usize>() <= u32::MAX as usize;
            small.then_some((rows, body)).ok_or(IngestError::TooLarge)
        });
        let (rows, body) = match encoded {
            Ok(r) => r,
            Err(e) => {
                // Der Platz muss zurück, sonst bleibt nach genug Fehlern jeder Aufrufer für immer stehen.
                self.push(Job::Unused)?;
                return Err(e);
            }
        };
        let frame = Frame::new(Kind::Rows, tenant.as_str(), rows.num_rows(), body);
        let (done, ticket) = bounded(1);
        self.push(Job::Rows {
            tenant: tenant.clone(),
            frame,
            rows,
            done,
        })?;
        Ok(Ticket(ticket))
    }

    fn push(&self, job: Job) -> Result<()> {
        let jobs = self.jobs.as_ref().expect("nur Drop nimmt den Sender weg");
        jobs.send(job).map_err(|_| IngestError::WorkerLost)
    }

    /// Reiht ein Paket ein und wartet, solange der Puffer voll ist.
    pub fn submit(&self, tenant: &TenantId, events: Vec<UsageEvent>) -> Result<Ticket> {
        self.check(&events)?;
        self.shared.check(tenant)?;
        self.permits.recv().map_err(|_| IngestError::WorkerLost)?;
        self.send(tenant, table::batch(&events))
    }

    /// Wie [`Ingestor::submit`], wartet aber nie: bei vollem Puffer kommt das Paket zurück.
    pub fn try_submit(&self, tenant: &TenantId, events: Vec<UsageEvent>) -> std::result::Result<Ticket, Rejected> {
        if let Err(error) = self.check(&events).and_then(|()| self.shared.check(tenant)) {
            return Err(Rejected { error, events });
        }
        if let Err(e) = self.permits.try_recv() {
            let error = match e {
                TryRecvError::Empty => IngestError::Full,
                TryRecvError::Disconnected => IngestError::WorkerLost,
            };
            return Err(Rejected { error, events });
        }
        self.send(tenant, table::batch(&events))
            .map_err(|error| Rejected { error, events })
    }

    /// Wie [`Ingestor::submit`], aber für Daten, die schon als Spalten vorliegen: ohne Kopie. Die Puffer
    /// gehen so ins WAL und ins Hot-Tier, wie sie sind. Nur ein kleiner Ausschnitt großer Puffer wird kopiert,
    /// sonst hielte er sie ganz im Speicher.
    pub fn submit_columns(&self, tenant: &TenantId, rows: RecordBatch) -> Result<Ticket> {
        let rows = table::admit(&rows, self.shared.cfg.max_rows)?;
        self.shared.check(tenant)?;
        self.permits.recv().map_err(|_| IngestError::WorkerLost)?;
        self.send(tenant, Ok(rows))
    }

    /// Alle bestätigten Zeilen des Mandanten. Wartet nie, auch nicht auf Schreiber. Leer, wenn es den
    /// Mandanten nicht gibt.
    pub fn snapshot(&self, tenant: &TenantId) -> Arc<Snapshot> {
        self.shared
            .tenants
            .load()
            .get(tenant)
            .map(|s| s.load_full())
            .unwrap_or_default()
    }

    /// Die Zeilen des Mandanten, die zum Filter passen, aus Speicher und Dateien. Blöcke, die laut Zone-Map
    /// nichts beitragen, werden weder gelesen noch entpackt.
    pub fn scan(&self, tenant: &TenantId, filter: &Filter) -> Result<Scan> {
        let Some(slot) = self.shared.tenants.load().get(tenant).cloned() else {
            return Ok(Scan::default());
        };
        scan::scan(tenant, &slot, &slot.load_full(), &self.shared.cache, filter)
    }

    fn wait(&self, job: impl FnOnce(Sender<()>) -> Job) -> Result<()> {
        let (done, wait) = bounded(1);
        self.push(job(done))?;
        wait.recv().map_err(|_| IngestError::WorkerLost)
    }

    /// Wartet, bis alles bisher Bestätigte in Parquet steht.
    pub fn flush(&self) -> Result<()> {
        self.wait(|done| Job::Flush { done })
    }

    /// Wie [`Ingestor::flush`], und legt danach kleine Dateien zusammen, auch wenn es wenige sind.
    pub fn compact(&self) -> Result<()> {
        self.flush()?;
        let (done, wait) = bounded(1);
        let compact = self.compact.as_ref().expect("nur Drop nimmt den Sender weg");
        compact.send(Compact::All(done)).map_err(|_| IngestError::WorkerLost)?;
        wait.recv().map_err(|_| IngestError::WorkerLost)
    }

    /// Löscht Dateien, deren jüngste Zeile vor `before_ms` liegt, bei allen Mandanten. Liefert ihre Zahl.
    /// Neue Leser sehen sie nach der Rückkehr nicht mehr; vom Datenträger verschwinden sie nach
    /// [`Config::delete_grace`]. Eine Zeile bleibt höchstens [`Config::max_file_span`] länger als verlangt,
    /// Dateien von vor dieser Grenze entsprechend ihrer Spanne.
    pub fn expire(&self, before_ms: i64) -> Result<usize> {
        let (done, wait) = bounded(1);
        let compact = self.compact.as_ref().expect("nur Drop nimmt den Sender weg");
        let job = Compact::Expire {
            before: before_ms,
            done,
        };
        compact.send(job).map_err(|_| IngestError::WorkerLost)?;
        wait.recv().map_err(|_| IngestError::WorkerLost)
    }

    /// Was [`Ingestor::open`] am Ende des WAL abschneiden musste. `None`: nichts war beschädigt. Bestätigte
    /// Zeilen sind nie darunter, die führen zu [`IngestError::Corrupt`].
    pub fn recovery(&self) -> Option<Recovery> {
        self.recovery
    }

    /// Löscht alle `usage_events` eines Mandanten, auch aus WAL und Hot-Tier. Nach der Rückkehr stehen
    /// sie in keiner Datei dieses Ziels mehr und nicht im Block-Cache. Nur das Verzeichnis zu löschen reicht nicht.
    pub fn erase(&self, tenant: &TenantId) -> Result<()> {
        files::refuse_symlinks(&self.shared.root, tenant)?;
        self.wait(|done| Job::Erase {
            tenant: tenant.clone(),
            frame: Frame::new(Kind::Erase, tenant.as_str(), 0, Vec::new()),
            done,
        })?;
        self.shared.cache.forget(tenant);
        Ok(())
    }

    /// Letzter Fehler beim Schreiben oder Verdichten im Hintergrund. Bestätigte Zeilen stehen trotzdem
    /// im WAL; der Hintergrund versucht es weiter. Hat der Schreiber selbst aufgehört, bleibt der Fehler
    /// stehen, und jedes weitere Paket bekommt [`IngestError::WorkerLost`].
    pub fn background_error(&self) -> Option<Arc<String>> {
        let fatal = self.shared.fatal.load_full();
        fatal.or_else(|| self.shared.error.load_full())
    }
}

impl Drop for Ingestor {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        self.jobs = None;
        self.compact = None;
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Absturz direkt nach dem Grabstein, bevor im Hintergrund etwas gelöscht wurde: das nächste Öffnen
    /// löscht zu Ende.
    #[test]
    fn an_erase_is_finished_after_a_crash() {
        let root = std::env::temp_dir().join(format!("ocdb-erase-{}", std::process::id()));
        let a = TenantId::new("a").unwrap();
        let cfg = Config {
            flush_interval: Duration::from_secs(3600),
            ..Config::default()
        };
        let event = |ts_ms| UsageEvent {
            ts_ms,
            event: EventKind::Query,
            query_hash: None,
            hit: None,
            latency_us: None,
            cost_tokens: None,
            lesson_row_id: None,
            injected_tokens: None,
            prevented_tokens: None,
            prevented_error: None,
        };
        let ing = Ingestor::open(&root, cfg).unwrap();
        ing.submit(&a, vec![event(1)]).unwrap().wait().unwrap();
        ing.flush().unwrap();
        let file = ing.snapshot(&a).files[0].clone();
        ing.submit(&a, vec![event(2)]).unwrap().wait().unwrap();
        drop(ing);

        let lock = wal::lock(&root).unwrap();
        let (mut wal, old, _) = Wal::open(&root, lock, 1 << 20, file.hi).unwrap();
        assert_eq!(old.iter().map(|(_, f)| f.len()).sum::<usize>(), 1);
        wal.commit(&mut [Frame::new(Kind::Erase, "a", 0, Vec::new())], &|_| false)
            .unwrap();
        drop(wal);
        assert!(file.path.exists());

        let ing = Ingestor::open(&root, cfg).unwrap();
        assert_eq!(ing.snapshot(&a).rows(), 0);
        // Wartet, bis das Aufräumen davor durch ist.
        ing.erase(&TenantId::new("x").unwrap()).unwrap();
        assert!(!file.path.exists());
        drop(ing);
        fs::remove_dir_all(&root).unwrap();
    }

    fn frame(kind: Kind, tenant: &str, rows: usize) -> Frame {
        let body = match kind {
            Kind::Rows => columns::encode(&wal_rows(rows)).unwrap(),
            _ => Vec::new(),
        };
        Frame::new(kind, tenant, rows, body)
    }

    /// Absturz mit vollen Segmenten vor dem Grabstein: sie werden beim Öffnen frei, dürfen aber nicht als
    /// nächstes Segment weiterleben, denn darin stehen noch die Bytes des gelöschten Mandanten.
    #[test]
    fn segments_from_before_an_erase_are_not_reused_after_a_crash() {
        let root = std::env::temp_dir().join(format!("ocdb-tainted-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let cfg = Config {
            segment_bytes: 16 << 10,
            flush_interval: Duration::from_secs(3600),
            ..Config::default()
        };
        let lock = wal::lock(&root).unwrap();
        let (mut wal, ..) = Wal::open(&root, lock, cfg.segment_bytes, 0).unwrap();
        for _ in 0..3 {
            wal.commit(&mut [frame(Kind::Rows, "a", 50)], &|_| false).unwrap();
            let next = wal::allocate(wal.dir(), "next.spare", cfg.segment_bytes).unwrap();
            wal.rotate(next, &|_| false).unwrap();
        }
        wal.commit(&mut [frame(Kind::Erase, "a", 0)], &|_| false).unwrap();
        drop(wal);

        let ing = Ingestor::open(&root, cfg).unwrap();
        for _ in 0..4 {
            ing.flush().unwrap(); // Wechselt jedes Mal das Segment.
        }
        drop(ing);
        for e in fs::read_dir(root.join(WAL_DIR)).unwrap() {
            let p = e.unwrap().path();
            let found = fs::read(&p).unwrap().windows(9).any(|w| w == b"GEHEIMNIS");
            assert!(!found, "Bytes des gelöschten Mandanten in {}", p.display());
        }
        fs::remove_dir_all(&root).unwrap();
    }

    /// Der Hintergrund arbeitet nach dem Ende des Schreibers weiter; seine Erfolge verdecken das Ende nicht.
    #[test]
    fn the_end_of_the_writer_stays_visible() {
        let root = std::env::temp_dir().join(format!("ocdb-fatal-{}", std::process::id()));
        let ing = Ingestor::open(&root, Config::default()).unwrap();
        ing.shared.fatal.store(Some(Arc::new("Platte weg".into())));
        ing.flush().unwrap();
        assert_eq!(ing.background_error().unwrap().as_str(), "Platte weg");
        drop(ing);
        fs::remove_dir_all(&root).unwrap();
    }

    /// Ein Paket, das am Kodieren scheitert, gibt seinen Platz zurück.
    #[test]
    fn a_failed_batch_gives_its_permit_back() {
        let root = std::env::temp_dir().join(format!("ocdb-permit-{}", std::process::id()));
        let cfg = Config {
            queue_batches: 2,
            ..Config::default()
        };
        let ing = Ingestor::open(&root, cfg).unwrap();
        let a = TenantId::new("a").unwrap();
        for _ in 0..5 {
            ing.permits
                .recv_timeout(Duration::from_secs(10))
                .expect("Platz verloren");
            assert!(ing.send(&a, Err(IngestError::Schema)).is_err());
        }
        drop(ing);
        fs::remove_dir_all(&root).unwrap();
    }

    /// Mandanten, von denen nichts übrig ist, belegen keinen Speicher; Abweisen und Nachsehen legt keinen an.
    #[test]
    fn erased_and_unknown_tenants_are_forgotten() {
        let root = std::env::temp_dir().join(format!("ocdb-forget-{}", std::process::id()));
        let ing = Ingestor::open(&root, Config::default()).unwrap();
        let known = || ing.shared.tenants.load().len();
        let t = |i: i32| TenantId::new(&format!("t{i}")).unwrap();
        for i in 0..5 {
            ing.submit_columns(&t(i), wal_rows(1)).unwrap().wait().unwrap();
            ing.snapshot(&t(100 + i));
            assert!(ing.submit(&t(200 + i), Vec::new()).is_err());
        }
        assert_eq!(known(), 5);
        for i in 0..5 {
            ing.erase(&t(i)).unwrap();
            ing.erase(&t(300 + i)).unwrap();
        }
        assert_eq!(known(), 0);
        ing.submit_columns(&t(0), wal_rows(3)).unwrap().wait().unwrap();
        assert_eq!(ing.snapshot(&t(0)).rows(), 3);
        ing.flush().unwrap();
        ing.erase(&t(1)).unwrap();
        drop(ing);
        // Leere Ordner Gelöschter zählen auch beim Öffnen nicht.
        let ing = Ingestor::open(&root, Config::default()).unwrap();
        assert_eq!(ing.shared.tenants.load().len(), 1);
        drop(ing);
        fs::remove_dir_all(&root).unwrap();
    }

    fn wal_rows(n: usize) -> RecordBatch {
        let e = UsageEvent {
            ts_ms: 1,
            event: EventKind::Recall,
            query_hash: Some("GEHEIMNIS".into()),
            hit: None,
            latency_us: None,
            cost_tokens: None,
            lesson_row_id: None,
            injected_tokens: None,
            prevented_tokens: None,
            prevented_error: None,
        };
        table::batch(&vec![e; n]).unwrap()
    }
}
