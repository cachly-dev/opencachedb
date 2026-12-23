//! Drei Threads hinter dem [`crate::Ingestor`]:
//!
//! * **commit** sammelt Pakete paralleler Schreiber ([`Gather`]), schreibt sie mit einem fsync ins WAL und
//!   macht sie danach im Hot-Tier sichtbar.
//! * **flush** schreibt ein abgeschlossenes Segment als sortierte Parquet-Datei je Mandant.
//! * **compact** legt kleine Dateien zusammen und löscht ersetzte nach einer Schonfrist.
//!
//! Sie teilen sich je Mandant einen unveränderlichen [`Snapshot`], der atomar ausgetauscht wird. Leser
//! warten nie.

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use arc_swap::{ArcSwap, ArcSwapOption};
use arrow_array::RecordBatch;
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};

use crate::files::{self, DataFile};
use crate::scan::Cache;
use crate::table;
use crate::wal::{self, Frame, Spare, Wal};
use crate::{Commit, Config, IngestError, Result, TenantId};

/// Pause nach einem Fehler, bevor Schreiben noch einmal versucht wird.
const PAUSE: Duration = Duration::from_millis(500);
/// Abstand, bevor eine nicht löschbare Datei wieder drankommt.
const RETRY: Duration = Duration::from_secs(5);
/// Bis hierhin werden kleine Pakete im Speicher zusammengelegt. Knapp gehalten: es kopiert im Commit-Thread, und
/// solange der kopiert, startet kein fsync. Mit 8192 kostete das ein Viertel des Durchsatzes.
const COALESCE_ROWS: usize = 1024;

/// Zeilen im Speicher, die noch nur im WAL-Segment `segment` stehen.
#[derive(Debug)]
pub struct Hot {
    pub segment: u64,
    /// Spalten wie [`crate::schema`], in der Reihenfolge der Ankunft.
    pub rows: RecordBatch,
}

/// Alle bestätigten Zeilen eines Mandanten zu einem Zeitpunkt. Jede steht genau einmal darin, entweder
/// in `hot` oder in `files`.
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    pub hot: Vec<Arc<Hot>>,
    /// Ersetzte Dateien bleiben noch [`Config::delete_grace`] liegen.
    pub files: Vec<DataFile>,
}

impl Snapshot {
    pub fn rows(&self) -> usize {
        self.hot.iter().map(|h| h.rows.num_rows()).sum::<usize>() + self.files.iter().map(|f| f.rows).sum::<usize>()
    }

    /// Hängt ein Paket an. Kleine werden wie bei einem Binärzähler zusammengelegt, damit viele
    /// winzige Pakete die Liste nicht wachsen lassen.
    pub(crate) fn push(&mut self, segment: u64, rows: RecordBatch) -> Result<()> {
        let mut last = Arc::new(Hot { segment, rows });
        while let Some(h) = self.hot.last() {
            let (a, b) = (h.rows.num_rows(), last.rows.num_rows());
            if h.segment != segment || a > 2 * b || a + b > COALESCE_ROWS {
                break;
            }
            let rows = arrow_select::concat::concat_batches(&table::SCHEMA, [&h.rows, &last.rows])?;
            last = Arc::new(Hot { segment, rows });
            self.hot.pop();
        }
        self.hot.push(last);
        Ok(())
    }
}

pub(crate) type Slot = Arc<ArcSwap<Snapshot>>;

#[derive(Debug)]
pub(crate) struct Shared {
    pub root: PathBuf,
    pub cfg: Config,
    pub cache: Cache,
    pub tenants: ArcSwap<HashMap<TenantId, Slot>>,
    /// Letzter Fehler im Hintergrund; `None`, sobald es wieder geht.
    pub error: ArcSwapOption<String>,
    /// Daran hat der Schreiber aufgehört. Bleibt stehen, auch wenn der Hintergrund weiterarbeitet.
    pub fatal: ArcSwapOption<String>,
    pub merging: Merging,
    pub stop: AtomicBool,
}

/// Wessen Dateien gerade zusammengelegt werden.
#[derive(Debug, Default)]
pub(crate) struct Merging(Mutex<Option<TenantId>>, Condvar);

impl Merging {
    /// Gilt bis zum Drop des Rückgabewerts. Vor dem Laden des Standes aufrufen.
    fn begin(&self, tenant: &TenantId) -> impl Drop + '_ {
        struct Done<'a>(&'a Merging);
        impl Drop for Done<'_> {
            fn drop(&mut self) {
                *self.0 .0.lock().unwrap_or_else(PoisonError::into_inner) = None;
                self.0 .1.notify_all();
            }
        }
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Some(tenant.clone());
        Done(self)
    }

    /// Wartet, bis kein Zusammenlegen eines dieser Mandanten mehr läuft. Eines, das erst nach ihrem Löschen
    /// beginnt, kennt die alten Dateien nicht mehr; andere Mandanten halten niemanden auf.
    fn finish(&self, tenants: &[TenantId]) {
        let now = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let ours = |now: &mut Option<TenantId>| now.as_ref().is_some_and(|t| tenants.contains(t));
        drop(self.1.wait_while(now, ours));
    }
}

impl Shared {
    /// Vor dem ersten Paket eines Mandanten: kein Symlink, und noch Platz unter [`Config::max_tenants`].
    /// Legt nichts an.
    pub fn check(&self, tenant: &TenantId) -> Result<()> {
        let now = self.tenants.load();
        if now.contains_key(tenant) {
            return Ok(());
        }
        if now.len() >= self.cfg.max_tenants {
            return Err(IngestError::TooManyTenants);
        }
        files::refuse_symlinks(&self.root, tenant)
    }

    /// Der Platz eines Mandanten; legt ihn beim ersten Mal an. Nur der Schreiber ändert die Tabelle, darum
    /// kann kein Paket in einem Platz landen, der gerade verschwindet.
    fn slot(&self, tenant: &TenantId) -> Slot {
        if let Some(s) = self.tenants.load().get(tenant) {
            return s.clone();
        }
        let (new, mut map) = (Slot::default(), HashMap::clone(&self.tenants.load()));
        map.insert(tenant.clone(), new.clone());
        self.tenants.store(Arc::new(map));
        new
    }

    /// Vergisst einen Mandanten. Wer den Platz noch in der Hand hat, findet ihn leer; ein neues Paket bekommt
    /// einen neuen. So wächst die Tabelle nicht mit jedem, der je da war.
    fn forget(&self, tenant: &TenantId) {
        let now = self.tenants.load();
        let Some(slot) = now.get(tenant) else { return };
        slot.store(Arc::default());
        let mut map = HashMap::clone(&now);
        map.remove(tenant);
        self.tenants.store(Arc::new(map));
    }

    /// Merkt sich einen Fehler, der vorbeigehen kann, und wartet kurz. `false`: es wird gerade geschlossen.
    fn pause(&self, e: &io::Error) -> bool {
        self.error.store(Some(Arc::new(e.to_string())));
        std::thread::sleep(PAUSE);
        !self.stop.load(Ordering::Relaxed)
    }

    /// `true`, wenn es geklappt hat.
    fn note<T>(&self, r: Result<T>) -> bool {
        self.error.store(r.as_ref().err().map(|e| Arc::new(e.to_string())));
        r.is_ok()
    }
}

/// Tauscht den Stand aus, wenn `ok` für ihn gilt. Sonst bleibt er, und das Ergebnis ist `false`.
fn swap(slot: &Slot, ok: impl Fn(&Snapshot) -> bool, change: impl Fn(&mut Snapshot)) -> bool {
    let before = slot.rcu(|s| {
        if !ok(s) {
            return s.clone();
        }
        let mut new = Snapshot::clone(s);
        change(&mut new);
        Arc::new(new)
    });
    ok(&before)
}

/// Fehler heißt: der Aufrufer wartet nicht mehr.
fn notify(done: &Sender<()>) {
    let _ = done.send(());
}

// Fast jede Nachricht ist die große Variante; eine Box würde nur zusätzlich belegen.
#[allow(clippy::large_enum_variant)]
pub(crate) enum Job {
    Rows {
        tenant: TenantId,
        frame: Frame,
        rows: RecordBatch,
        done: Sender<Result<Commit>>,
    },
    Erase {
        tenant: TenantId,
        frame: Frame,
        done: Sender<()>,
    },
    /// Ein Paket kam nicht zustande; sein Platz im Puffer ist wieder frei.
    Unused,
    /// Segment jetzt abschließen; `done`, wenn alles bis hierher in Parquet steht.
    Flush { done: Sender<()> },
}

/// Ein abgeschlossenes Segment.
#[derive(Default)]
pub(crate) struct Sealed {
    pub nr: u64,
    pub erased: Vec<TenantId>,
    pub done: Vec<Sender<()>>,
}

pub(crate) enum Compact {
    Check,
    /// Alles zusammenlegen, was unter die Höchstgröße passt.
    All(Sender<()>),
    /// Beim Öffnen gefunden: schon ersetzt.
    Replaced(Vec<PathBuf>),
    /// Dateien loslassen, deren jüngste Zeile vor `before` liegt.
    Expire {
        before: i64,
        done: Sender<usize>,
    },
}

/// Wie lange der nächste fsync auf weitere Pakete wartet.
///
/// Ein festes Fenster kostet jeden etwas, auch den einzelnen Schreiber, der auf niemanden warten muss. Dieses
/// endet, sobald alle da sind, die zuletzt gleichzeitig unterwegs waren, spätestens nach `window`. Ein Paket ist
/// unterwegs, solange es einen Platz im Puffer hat, also schon während sein Schreiber es noch kodiert.
#[derive(Debug, Default)]
pub(crate) struct Gather {
    /// Pakete, die beim vorigen fsync unterwegs waren. Ihre Schreiber kommen vermutlich gleich wieder.
    last: usize,
}

impl Gather {
    /// Füllt `group` auf. `in_flight` zählt die Pakete, die gerade einen Platz haben, `rows` die in einer Gruppe.
    fn fill<T>(
        &self,
        group: &mut Vec<T>,
        jobs: &Receiver<T>,
        cfg: &Config,
        in_flight: impl Fn() -> usize,
        is_batch: impl Fn(&T) -> bool,
    ) {
        let max = cfg.commit_batches;
        group.extend(jobs.try_iter().take(max.saturating_sub(group.len())));
        if group.is_empty() || cfg.commit_window.is_zero() {
            return;
        }
        let end = Instant::now() + cfg.commit_window;
        let mut batches = group.iter().filter(|j| is_batch(j)).count();
        // Ohne eigenes Paket wartet hier nur ein `flush` oder `erase`; das Fenster brächte ihm nichts.
        while batches > 0 && group.len() < max && batches < in_flight().max(self.last) {
            let Ok(j) = jobs.recv_deadline(end) else { return };
            batches += usize::from(is_batch(&j));
            group.push(j);
        }
    }
}

pub(crate) struct Committer {
    pub shared: Arc<Shared>,
    pub wal: Wal,
    pub jobs: Receiver<Job>,
    /// Hierhin geht der Platz eines Pakets zurück, sobald es dauerhaft ist.
    pub permits: Sender<()>,
    pub sealed: Sender<Sealed>,
    pub spares: Receiver<Spare>,
    /// Segmente bis hierher enthalten Zeilen gelöschter Mandanten und werden nie wiederverwendet.
    pub tainted: u64,
}

impl Committer {
    pub fn run(mut self) {
        let mut born = Instant::now();
        let mut gather = Gather::default();
        loop {
            let first = if self.wal.is_empty() {
                match self.jobs.recv() {
                    Ok(j) => {
                        born = Instant::now();
                        Some(j)
                    }
                    Err(_) => return,
                }
            } else {
                match self.jobs.recv_deadline(born + self.shared.cfg.flush_interval) {
                    Ok(j) => Some(j),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => return,
                }
            };
            let cfg = &self.shared.cfg;
            let in_flight = || cfg.queue_batches - self.permits.len();
            let mut group: Vec<Job> = first.into_iter().collect();
            gather.fill(&mut group, &self.jobs, cfg, in_flight, |j| {
                matches!(j, Job::Rows { .. })
            });
            let mut seal = Sealed::default();
            let r = self.commit(group, &mut seal, &mut gather);
            let due = self.wal.full() || born.elapsed() >= self.shared.cfg.flush_interval;
            let r = r.and_then(|()| {
                // Beim Schließen nur noch ins WAL: das nächste Öffnen macht daraus Parquet.
                if self.stopping() || (!due && seal.done.is_empty()) {
                    return Ok(());
                }
                if !seal.erased.is_empty() {
                    self.tainted = self.wal.nr;
                }
                let Some(next) = self.next_segment()? else {
                    return Ok(());
                };
                seal.nr = self.wal.rotate(next, &|e| self.shared.pause(e))?;
                born = Instant::now();
                // Wartet, wenn flush nicht nachkommt: so bleibt auch das Hot-Tier begrenzt.
                match self.sealed.send(seal) {
                    Err(_) if !self.stopping() => Err(IngestError::WorkerLost),
                    _ => Ok(()),
                }
            });
            if let Err(e) = r {
                // Nach einem gescheiterten fsync weiß niemand, was auf der Platte steht. Nichts mehr
                // annehmen; ein neues Öffnen liest nach, was wirklich da ist.
                self.shared.fatal.store(Some(Arc::new(e.to_string())));
                return;
            }
        }
    }

    fn stopping(&self) -> bool {
        self.shared.stop.load(Ordering::Relaxed)
    }

    /// Platz für das nächste Segment. Das alte ist hier noch offen, darum ist eine volle Platte kein Ende:
    /// warten, bis wieder etwas frei ist. `None`: vorher wurde geschlossen.
    fn next_segment(&self) -> Result<Option<PathBuf>> {
        match self.spares.try_recv() {
            Ok(s) if s.held > self.tainted => return Ok(Some(s.path)),
            Ok(s) => files::remove(&s.path)?,
            Err(_) => {}
        }
        loop {
            match wal::allocate(self.wal.dir(), "next.spare", self.shared.cfg.segment_bytes) {
                Ok(path) => return Ok(Some(path)),
                Err(e) if !self.shared.pause(&e) => return Ok(None),
                Err(_) => {}
            }
        }
    }

    fn commit(&mut self, group: Vec<Job>, seal: &mut Sealed, gather: &mut Gather) -> Result<()> {
        let (mut frames, mut jobs) = (Vec::with_capacity(group.len()), Vec::with_capacity(group.len()));
        let shared = &self.shared;
        type Publish<'a> = Box<dyn FnOnce(u64) -> Result<()> + 'a>;
        for j in group {
            let publish: Publish = match j {
                Job::Rows {
                    tenant,
                    frame,
                    rows,
                    done,
                } => {
                    frames.push(frame);
                    let permits = self.permits.clone();
                    Box::new(move |segment| {
                        let n = rows.num_rows();
                        // Erst sichtbar, dann bestätigt: wer die Quittung hat, sieht seine Zeilen.
                        publish(&shared.slot(&tenant), segment, &rows)?;
                        let _ = permits.send(());
                        // Fehler heißt: der Aufrufer hat die Quittung weggeworfen.
                        let _ = done.send(Ok(Commit { segment, rows: n }));
                        Ok(())
                    })
                }
                Job::Erase { tenant, frame, done } => {
                    frames.push(frame);
                    seal.erased.push(tenant.clone());
                    seal.done.push(done);
                    Box::new(move |_| {
                        shared.forget(&tenant);
                        Ok(())
                    })
                }
                Job::Unused => {
                    let _ = self.permits.send(());
                    continue;
                }
                Job::Flush { done } => {
                    seal.done.push(done);
                    continue;
                }
            };
            jobs.push(publish);
        }
        if !frames.is_empty() {
            self.wal.commit(&mut frames, &|e| shared.pause(e))?;
        }
        // Vor den Quittungen: danach sind die Plätze dieser Gruppe wieder frei.
        gather.last = self.shared.cfg.queue_batches - self.permits.len();
        jobs.into_iter().try_for_each(|publish| publish(self.wal.nr))
    }
}

fn publish(slot: &Slot, segment: u64, rows: &RecordBatch) -> Result<()> {
    let mut failed = None;
    slot.rcu(|s| {
        let mut new = Snapshot::clone(s);
        failed = new.push(segment, rows.clone()).err();
        new
    });
    failed.map_or(Ok(()), Err)
}

pub(crate) struct Flusher {
    pub shared: Arc<Shared>,
    pub wal_dir: PathBuf,
    pub sealed: Receiver<Sealed>,
    pub spares: (Sender<Spare>, Receiver<Spare>),
    pub compact: Sender<Compact>,
}

impl Flusher {
    /// `old`: beim Öffnen vorgefundene Segmente.
    pub fn run(self, old: Vec<Sealed>) {
        if let Ok(path) = wal::allocate(&self.wal_dir, "first.spare", self.shared.cfg.segment_bytes) {
            let _ = self.spares.0.try_send(Spare { path, held: u64::MAX });
        }
        for seal in old.into_iter().chain(self.sealed.iter()) {
            // Bei Fehlern (Platte voll) bleibt das Segment im WAL; der Schreiber staut sich zurück.
            while !self.shared.note(self.flush(&seal)) {
                if self.shared.stop.load(Ordering::Relaxed) {
                    return;
                }
                std::thread::sleep(PAUSE);
            }
            seal.done.iter().for_each(notify);
            let _ = self.compact.send(Compact::Check);
        }
    }

    /// Schreibt die Zeilen eines Mandanten aus Segment `nr` als Parquet-Datei.
    fn flush_tenant(&self, nr: u64, tenant: &TenantId, slot: &Slot) -> Result<()> {
        let snapshot = slot.load_full();
        let hot: Vec<_> = snapshot.hot.iter().filter(|h| h.segment == nr).collect();
        if hot.is_empty() {
            return Ok(());
        }
        let rows = table::merge(hot.iter().map(|h| &h.rows))?;
        let file = files::write(&self.shared.root, tenant, nr, nr, &rows)?;
        let there = |s: &Snapshot| s.hot.iter().any(|h| h.segment == nr);
        if !swap(slot, there, |s| {
            s.hot.retain(|h| h.segment != nr);
            s.files.push(file.clone());
        }) {
            files::remove_data(&file.path)?; // Der Mandant wurde inzwischen gelöscht.
        }
        Ok(())
    }

    fn flush(&self, seal: &Sealed) -> Result<()> {
        let nr = seal.nr;
        let tenants = self.shared.tenants.load();
        // Ein Auftrag je Mandant. Scheitert einer, kommen die anderen trotzdem dran. Das Segment bleibt dann
        // im WAL, und der nächste Versuch überspringt, was schon in einer Datei steht.
        let todo = Mutex::new(tenants.iter());
        let work = || -> Result<()> {
            let mut result = Ok(());
            loop {
                let next = todo.lock().unwrap_or_else(PoisonError::into_inner).next();
                let Some((tenant, slot)) = next else { return result };
                result = result.and(self.flush_tenant(nr, tenant, slot));
            }
        };
        std::thread::scope(|s| {
            let others: Vec<_> = (1..self.shared.cfg.flush_threads).map(|_| s.spawn(work)).collect();
            let own = work();
            let lost = |_| Err(IngestError::WorkerLost);
            others
                .into_iter()
                .map(|t| t.join().unwrap_or_else(lost))
                .fold(own, Result::and)
        })?;
        // Jetzt steht jede Zeile des Segments in Parquet.
        let path = wal::segment_path(&self.wal_dir, nr);
        if !seal.erased.is_empty() {
            // Erst die Dateien, dann der Grabstein: stirbt der Prozess dazwischen, löscht das nächste Öffnen
            // zu Ende. Umgekehrt kämen die Zeilen zurück.
            self.shared.merging.finish(&seal.erased);
            each(&seal.erased, |t| files::purge(&self.shared.root, t, nr))?;
            files::remove(&path)?;
            for s in self.spares.1.try_iter() {
                files::remove(&s.path)?;
            }
        } else if path.exists() {
            let spare = self.wal_dir.join(format!("{nr:016x}.spare"));
            let whole = fs::symlink_metadata(&path)?.len() >= self.shared.cfg.segment_bytes;
            fs::rename(&path, &spare)?;
            // Vor dem Weitergeben: sonst stünde nach einem Stromausfall womöglich unter dem alten Namen schon
            // der neue Inhalt, und das Öffnen hielte ihn für beschädigt.
            wal::sync_dir(&self.wal_dir)?;
            if !whole
                || self
                    .spares
                    .0
                    .try_send(Spare {
                        path: spare.clone(),
                        held: nr,
                    })
                    .is_err()
            {
                files::remove(&spare)?;
            }
        }
        wal::sync_dir(&self.wal_dir)?;
        Ok(())
    }
}

/// Führt `f` für alle aus und meldet den ersten Fehler.
fn each<T>(all: &[T], f: impl Fn(&T) -> Result<()>) -> Result<()> {
    all.iter().map(f).fold(Ok(()), Result::and)
}

/// Löscht fällige Dateien. Was sich nicht löschen lässt, kommt später wieder dran, nicht sofort.
fn sweep(replaced: &mut Vec<(Instant, PathBuf)>, now: Instant) -> Result<()> {
    let mut result = Ok(());
    replaced.retain_mut(|(due, p)| {
        if *due > now {
            return true;
        }
        let r = files::remove_data(p);
        let failed = r.is_err();
        *due = now + RETRY;
        result = std::mem::replace(&mut result, Ok(())).and(r);
        failed
    });
    replaced.sort_by_key(|(due, _)| *due);
    result
}

pub(crate) struct Compactor {
    pub shared: Arc<Shared>,
    pub todo: Receiver<Compact>,
}

impl Compactor {
    pub fn run(self) {
        // Ersetzte Dateien; Leser mit älterem Stand dürfen sie noch kurz öffnen.
        let mut replaced: Vec<(Instant, PathBuf)> = Vec::new();
        let grace = self.shared.cfg.delete_grace;
        loop {
            let next = match replaced.first() {
                Some((due, _)) => self.todo.recv_deadline(*due),
                None => self.todo.recv().map_err(|_| RecvTimeoutError::Disconnected),
            };
            let now = Instant::now();
            match next {
                Ok(Compact::Check) => self.merge_all(false, &mut replaced),
                Ok(Compact::All(done)) => {
                    self.merge_all(true, &mut replaced);
                    let _ = done.send(());
                }
                Ok(Compact::Replaced(old)) => replaced.extend(old.into_iter().map(|p| (now + grace, p))),
                Ok(Compact::Expire { before, done }) => {
                    let old = self.expire(before);
                    let _ = done.send(old.len());
                    replaced.extend(old.into_iter().map(|p| (now + grace, p)));
                }
                Err(RecvTimeoutError::Timeout) => {}
                // Was jetzt noch liegt, räumt das nächste Öffnen weg.
                Err(RecvTimeoutError::Disconnected) => return,
            }
            if let Err(e) = sweep(&mut replaced, Instant::now()) {
                self.shared.error.store(Some(Arc::new(e.to_string())));
            }
        }
    }

    /// Nimmt abgelaufene Dateien aus allen Ständen. Nur dieser Thread ersetzt Dateien; daneben kann ein
    /// Mandant höchstens ganz verschwinden.
    fn expire(&self, before: i64) -> Vec<PathBuf> {
        let mut gone = Vec::new();
        for slot in self.shared.tenants.load().values() {
            let old = |f: &DataFile| f.span.1 < before;
            let was = slot.rcu(|s| {
                if !s.files.iter().any(old) {
                    return s.clone();
                }
                let mut new = Snapshot::clone(s);
                new.files.retain(|f| !old(f));
                Arc::new(new)
            });
            gone.extend(was.files.iter().filter(|f| old(f)).map(|f| f.path.to_path_buf()));
        }
        gone
    }

    fn merge_all(&self, all: bool, replaced: &mut Vec<(Instant, PathBuf)>) {
        for (tenant, slot) in self.shared.tenants.load().iter() {
            while !self.shared.stop.load(Ordering::Relaxed) {
                match self.merge_one(tenant, slot, all) {
                    Ok(Some(old)) => {
                        let due = Instant::now() + self.shared.cfg.delete_grace;
                        replaced.extend(old.into_iter().map(|p| (due, p)));
                    }
                    Ok(None) => break,
                    // Nichts verloren, die kleinen Dateien gelten weiter. Nächster Versuch beim
                    // nächsten Segment.
                    r => {
                        self.shared.note(r);
                        break;
                    }
                }
            }
        }
    }

    /// Legt die jüngsten Dateien eines Mandanten zusammen. Gibt die ersetzten zurück.
    fn merge_one(&self, tenant: &TenantId, slot: &Slot, all: bool) -> Result<Option<Vec<PathBuf>>> {
        let _merging = self.shared.merging.begin(tenant);
        let cfg = &self.shared.cfg;
        let now = slot.load_full();
        let Some(start) = files::plan(
            &now.files,
            cfg.compact_files,
            cfg.max_file_rows,
            cfg.max_file_span.as_millis() as u64,
            all,
        ) else {
            return Ok(None);
        };
        let old = &now.files[start..];
        let mut parts = Vec::new();
        for f in old {
            parts.extend(table::read(&f.path, tenant.as_str())?);
        }
        let rows = table::merge(&parts)?;
        drop(parts);
        let expected: usize = old.iter().map(|f| f.rows).sum();
        if rows.num_rows() != expected {
            return Err(io::Error::other("Verdichten hätte Zeilen verloren").into());
        }
        let (lo, hi) = (old[0].lo, old[old.len() - 1].hi);
        let file = files::write(&self.shared.root, tenant, lo, hi, &rows)?;
        let there = |s: &Snapshot| old.iter().all(|f| s.files.contains(f));
        let done = swap(slot, there, |s| {
            let at = s.files.iter().position(|f| f == &old[0]).expect("eben geprüft");
            s.files.splice(at..at + old.len(), [file.clone()]);
        });
        if !done {
            files::remove_data(&file.path)?; // Der Mandant wurde inzwischen gelöscht.
            return Ok(None);
        }
        Ok(Some(old.iter().map(|f| f.path.to_path_buf()).collect()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crossbeam_channel::unbounded;

    const LONG: Duration = Duration::from_secs(60);

    fn fill(last: usize, first: &[i32], in_flight: usize, cfg: &Config, jobs: &Receiver<i32>) -> Vec<i32> {
        let mut group = first.to_vec();
        // Negative Zahlen stehen für `flush` und `erase`.
        Gather { last }.fill(&mut group, jobs, cfg, || in_flight, |j| *j >= 0);
        group
    }

    #[test]
    fn the_window_waits_only_for_writers_that_exist() {
        let cfg = Config {
            commit_window: LONG,
            commit_batches: 3,
            ..Config::default()
        };
        let (tx, rx) = unbounded();
        let t = Instant::now();
        assert_eq!(fill(0, &[1], 1, &cfg, &rx), [1], "ein einzelner Schreiber wartet nie");
        assert_eq!(fill(0, &[-1], 5, &cfg, &rx), [-1], "flush wartet nie");
        tx.send(2).unwrap();
        assert_eq!(fill(0, &[1], 2, &cfg, &rx), [1, 2], "alle da");
        (3..9).for_each(|i| tx.send(i).unwrap());
        assert_eq!(fill(9, &[1], 9, &cfg, &rx), [1, 3, 4], "voll");
        assert_eq!(fill(9, &[1], 9, &cfg, &rx), [1, 5, 6]);
        assert!(t.elapsed() < LONG);

        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(20));
                tx.send(9).unwrap();
            });
            rx.try_iter().for_each(drop);
            assert_eq!(fill(0, &[1], 2, &cfg, &rx), [1, 9], "wartet auf das zweite Paket");
        });
        assert!(t.elapsed() < LONG);

        let window = Duration::from_millis(5);
        let short = Config {
            commit_window: window,
            ..cfg
        };
        let t = Instant::now();
        assert_eq!(fill(2, &[1], 1, &short, &rx), [1], "der andere kommt nicht wieder");
        assert!(t.elapsed() >= window);
        assert_eq!(fill(9, &[1], 9, &Config::default(), &rx), [1], "ohne Fenster");
    }

    /// Eine nicht löschbare Datei blieb sofort wieder fällig: der Thread drehte sich ohne Pause.
    #[test]
    fn a_file_that_cannot_be_deleted_waits_for_its_next_turn() {
        let stuck = std::env::temp_dir().join(format!("ocdb-sweep-{}", std::process::id()));
        fs::create_dir_all(&stuck).unwrap(); // ein Verzeichnis lässt sich nicht als Datei löschen
        let now = Instant::now();
        let mut replaced = vec![(now, stuck.clone()), (now, stuck.join("weg"))];
        assert!(sweep(&mut replaced, now).is_err());
        assert_eq!(replaced, [(now + RETRY, stuck.clone())]);
        fs::remove_dir(&stuck).unwrap();
        assert!(sweep(&mut replaced, now + RETRY).is_ok());
        assert!(replaced.is_empty());
    }
}
