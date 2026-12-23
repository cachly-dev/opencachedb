//! Eine Scherbe: alle Zeilen, deren Schlüssel einem Kern gehören, mit eigenem Index und eigenem WAL.
//!
//! ```text
//! <ziel>/META                 Zahl der Scherben, Startwerte des Hashs
//!       /.lock                ein Prozess je Ziel
//!       /<scherbe>/<nr>.log   Rahmen, vorab belegt; <nr> zählt hoch und kommt nie zweimal vor
//!                 /<nr>.ckp   Prüfpunkt: ersetzt alles vor Segment <nr>
//! ```
//!
//! **Schreiben.** Änderungen sammeln sich im offenen Puffer. [`Shard::poll`] schickt ihn als einen Rahmen los
//! (Group-Commit), während der nächste sich füllt. In den Index kommt eine Änderung erst, wenn ihr Rahmen und alle davor
//! dauerhaft sind: Leser sehen nie etwas, das ein Absturz noch zurücknehmen kann.
//!
//! **Prüfpunkt.** Hat das WAL `checkpoint_bytes` erreicht, kopiert die Scherbe ihre Zeilen, je [`Shard::poll`] höchstens
//! [`PART`] Bytes, und nimmt dazwischen weiter Änderungen an. Der Prüfpunkt mischt deshalb Fassungen aus der Zeit, in
//! der er entstand. Das genügt: beim Öffnen kommen alle Rahmen ab Segment `<nr>` noch einmal darüber, und jede Änderung
//! ersetzt oder löscht eine ganze Zeile. Ein Hilfsthread schreibt die Teile auf die Platte und gibt die alten Segmente
//! frei. Er ist der einzige andere Thread, und auf dem Weg einer Änderung kommt er nicht vor.

use std::collections::VecDeque;
use std::fs::{self, File, TryLockError};
use std::hash::{BuildHasher, RandomState};
use std::io::{self, Write};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;

use crate::frame::{self, BLOCK, HEAD};
use crate::index::Index;
use crate::io::{Backend, Buffers, Io};
use crate::row::{self, Hasher, Key, MAX_VALUE};
use crate::{Error, Result};

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Zahl der Scherben, eine je Kern. Steht nach dem Anlegen fest.
    pub shards: usize,
    pub backend: Backend,
    /// So viele Rahmen je Scherbe sind höchstens zugleich unterwegs. 1 war auf der Messmaschine am schnellsten: was
    /// währenddessen ankommt, füllt den nächsten Rahmen, und die Platte schafft wenige volle leichter als viele leere.
    pub depth: usize,
    /// Größe eines Schreibpuffers und damit eines Rahmens.
    pub frame_bytes: usize,
    pub segment_bytes: u64,
    /// So viel WAL je Scherbe, bis ein Prüfpunkt es ersetzt. Begrenzt auch die Dauer des Öffnens.
    pub checkpoint_bytes: u64,
    /// Obergrenze für Zeilen und Tabelle je Scherbe.
    pub max_index_bytes: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            shards: std::thread::available_parallelism().map_or(1, |n| n.get()),
            backend: Backend::Auto,
            depth: 1,
            frame_bytes: 256 << 10,
            segment_bytes: 32 << 20,
            checkpoint_bytes: 128 << 20,
            max_index_bytes: 256 << 20,
        }
    }
}

/// Nummer des Rahmens, in dem eine Änderung steht.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Lsn(u64);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub rows: usize,
    pub index_bytes: usize,
    /// Geschriebene Rahmen und ihre Bytes, mit Kopf und Nullen.
    pub frames: u64,
    pub wal_bytes: u64,
    pub checkpoints: u64,
    /// So oft musste ein Wechsel auf das nächste Segment warten.
    pub segment_waits: u64,
}

struct Flight {
    buf: usize,
    /// Länge der Zeilen im Rahmen.
    len: usize,
    size: usize,
    done: bool,
}

enum Job {
    /// Das Segment mit dieser Nummer anlegen.
    Segment(u64),
    /// Die ersten Bytes dieses Puffers an den Prüfpunkt `nr` anhängen.
    Part { nr: u64, part: Buffers, len: usize },
    /// Der Prüfpunkt ist vollständig.
    Finish,
}

enum Done {
    Segment(io::Result<File>),
    /// Der Puffer kommt zurück. Ein Fehler steht erst in der Antwort auf `Finish`.
    Part(Buffers),
    Checkpoint(io::Result<()>),
}

pub struct Shard {
    hasher: Hasher,
    mark: u64,
    index: Index,
    // Vor `bufs`: der Ring muss weg sein, bevor der angemeldete Speicher frei wird.
    io: Io,
    bufs: Buffers,
    free: Vec<usize>,
    /// Offener Puffer und Länge der Zeilen darin.
    open: Option<(usize, usize)>,
    flights: VecDeque<Flight>,
    /// Nummer des nächsten Rahmens. Alle unterhalb von `durable` sind bestätigt und im Index.
    next: u64,
    durable: u64,
    segment: u64,
    at: u64,
    /// Erstes Segment, das der letzte angestoßene Prüfpunkt nicht ersetzt.
    base: u64,
    /// Der laufende Rundgang: Nummer des Prüfpunkts und des nächsten Rahmens darin.
    walk: Option<(u64, u64)>,
    /// Leere Puffer für Teile. Sind alle beim Hilfsthread, wartet der Prüfpunkt, nicht die Scherbe.
    parts: Vec<Buffers>,
    checkpointing: bool,
    failed: bool,
    cfg: Config,
    stats: Stats,
    jobs: Option<Sender<Job>>,
    done: Receiver<Done>,
    /// Das nächste Segment, wenn es schon da ist.
    spare: Option<File>,
    helper: Option<JoinHandle<()>>,
    _lock: Arc<File>,
}

impl std::fmt::Debug for Shard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Shard({:?}, {:?})", self.io, self.stats())
    }
}

fn path(dir: &Path, nr: u64, ext: &str) -> PathBuf {
    dir.join(format!("{nr:020}.{ext}"))
}

fn sync_dir(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}

fn direct(path: &Path) -> io::Result<File> {
    File::options().write(true).custom_flags(libc::O_DIRECT).open(path)
}

fn create_direct(path: &Path) -> io::Result<File> {
    File::options()
        .write(true)
        .create(true)
        .truncate(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
}

/// Legt Segment `nr` an: eine nicht mehr gebrauchte Datei unter neuem Namen oder eine neue voller Nullen. In beiden
/// Fällen sind die Blöcke schon belegt und beschrieben. Erst wenn der Name dauerhaft ist, darf ein Rahmen hinein.
///
/// Die Nullen gehen in kleinen Stücken und eins nach dem anderen auf die Platte. In einem Schwall über den
/// Seiten-Cache hielten sie die Rahmen aller Scherben bis zu 30 ms auf.
fn create_segment(dir: &Path, nr: u64, size: u64, old: &mut Vec<PathBuf>) -> io::Result<File> {
    let to = path(dir, nr, "log");
    if let Some(from) = old.pop() {
        fs::rename(from, &to)?;
    } else {
        let tmp = dir.join("next.tmp");
        let f = create_direct(&tmp)?;
        let zeros = Buffers::new(1, PART);
        let mut at = 0;
        while at < size {
            f.write_all_at(zeros.get(0), at)?;
            at += PART as u64;
        }
        f.sync_all()?;
        fs::rename(&tmp, &to)?;
    }
    sync_dir(dir)?;
    direct(&to)
}

/// Größe eines Teils des Prüfpunkts. So viel kopiert eine Scherbe höchstens am Stück.
const PART: usize = 64 << 10;
const PARTS: usize = 4;

/// Ein Prüfpunkt, der gerade entsteht.
struct Checkpoint {
    nr: u64,
    file: File,
    at: u64,
}

impl Checkpoint {
    fn create(dir: &Path, nr: u64) -> io::Result<Checkpoint> {
        let file = create_direct(&path(dir, nr, "tmp"))?;
        Ok(Checkpoint { nr, file, at: 0 })
    }
    fn append(&mut self, part: &[u8]) -> io::Result<()> {
        self.file.write_all_at(part, self.at)?;
        self.at += part.len() as u64;
        Ok(())
    }
    /// Ersetzt alles vor `nr` und gibt die Segmente zurück, die niemand mehr braucht. Das Umbenennen schaltet um:
    /// vorher gelten die alten Dateien, danach der Prüfpunkt.
    fn finish(self, dir: &Path) -> io::Result<Vec<PathBuf>> {
        self.file.sync_all()?;
        fs::rename(path(dir, self.nr, "tmp"), path(dir, self.nr, "ckp"))?;
        sync_dir(dir)?;
        let mut old = Vec::new();
        for (n, ext, p) in list(dir)? {
            match ext {
                Ext::Log if n < self.nr => old.push(p),
                Ext::Checkpoint if n < self.nr => fs::remove_file(p)?,
                _ => {}
            }
        }
        Ok(old)
    }
}

/// Füllt den nächsten Rahmen eines Prüfpunkts und gibt seine Länge auf der Platte zurück. Rahmen 0 nennt nur die Nummer
/// des ersten Rahmens im WAL dahinter, der letzte ist leer. Danach ist `true` das zweite Ergebnis.
fn next_part(index: &mut Index, out: &mut [u8], mark: u64, (nr, no): (u64, u64), next: u64) -> (usize, bool) {
    let len = if no == 0 {
        out[HEAD..HEAD + 8].copy_from_slice(&next.to_le_bytes());
        8
    } else {
        index.fill(&mut out[HEAD..])
    };
    (frame::seal(out, len, mark, nr, no, no), len == 0)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ext {
    Log,
    Checkpoint,
    Tmp,
}

fn list(dir: &Path) -> io::Result<Vec<(u64, Ext, PathBuf)>> {
    let mut out = Vec::new();
    for e in fs::read_dir(dir)? {
        let p = e?.path();
        let ext = match p.extension().and_then(|e| e.to_str()) {
            Some("log") => Ext::Log,
            Some("ckp") => Ext::Checkpoint,
            _ => Ext::Tmp,
        };
        let nr = p.file_stem().and_then(|s| s.to_str()?.parse().ok());
        out.push((nr.unwrap_or(0), ext, p));
    }
    out.sort_by_key(|e| e.0);
    Ok(out)
}

fn help(dir: &Path, cfg: &Config, jobs: &Receiver<Job>, done: &Sender<Done>) {
    let mut old = Vec::new();
    let mut now: Option<io::Result<Checkpoint>> = None;
    while let Ok(job) = jobs.recv() {
        let answer = match job {
            Job::Segment(nr) => Done::Segment(create_segment(dir, nr, cfg.segment_bytes, &mut old)),
            Job::Part { nr, part, len } => {
                let c = now.take().unwrap_or_else(|| Checkpoint::create(dir, nr));
                now = Some(c.and_then(|mut c| c.append(&part.get(0)[..len]).map(|()| c)));
                Done::Part(part)
            }
            Job::Finish => {
                let c = now.take().unwrap_or(Err(io::ErrorKind::NotFound.into()));
                Done::Checkpoint(c.and_then(|c| c.finish(dir)).map(|mut unused| {
                    // Vorrat für die Zeit bis zum nächsten Prüfpunkt; der Rest soll keinen Platz belegen.
                    old.append(&mut unused);
                    let keep = (cfg.checkpoint_bytes / cfg.segment_bytes) as usize + 1;
                    for p in old.drain(old.len().min(keep)..) {
                        let _ = fs::remove_file(p);
                    }
                }))
            }
        };
        if done.send(answer).is_err() {
            return;
        }
    }
}

struct Recovered {
    index: Index,
    next: u64,
    /// Freie Nummer hinter allen Dateien.
    segment: u64,
    /// Ob es überhaupt etwas umzuschreiben gibt.
    found: bool,
}

/// Baut den Stand aus dem letzten Prüfpunkt und den Segmenten dahinter. Ändert nichts auf der Platte.
fn recover(dir: &Path, hasher: &Hasher, mark: u64) -> Result<Recovered> {
    let files = list(dir)?;
    let mut index = Index::new();
    let mut next = 0;
    let base = files.iter().rfind(|f| f.1 == Ext::Checkpoint);
    if let Some((nr, _, p)) = base {
        let corrupt = || Error::Corrupt(p.clone());
        let data = fs::read(p)?;
        let mut at = 0;
        for no in 0.. {
            let f = data.get(at..).and_then(|b| frame::read(b, mark, *nr));
            let f = f.filter(|f| f.no == no).ok_or_else(corrupt)?;
            if no == 0 {
                next = u64::from_le_bytes(f.body.try_into().map_err(|_| corrupt())?);
            } else if f.body.is_empty() {
                break;
            } else {
                index.apply_all(hasher, f.body).ok_or_else(corrupt)?;
            }
            at += f.size;
        }
    }
    let base = base.map_or(0, |b| b.0);
    let logs: Vec<_> = files.iter().filter(|f| f.1 == Ext::Log && f.0 >= base).collect();
    let mut hole = false;
    for (i, (nr, _, p)) in logs.iter().enumerate() {
        if *nr != base + i as u64 {
            return Err(Error::Corrupt(p.clone()));
        }
        let data = fs::read(p)?;
        let mut at = 0;
        while let Some(f) = frame::read(&data[at..], mark, *nr).filter(|f| !hole && f.no == next) {
            index
                .apply_all(hasher, f.body)
                .ok_or_else(|| Error::Corrupt(p.clone()))?;
            next += 1;
            at += f.size;
        }
        // Hinter der ersten Lücke zählt nichts mehr. Steht dort aber ein Rahmen, der sie schon für bestätigt
        // hielt, fehlt Bestätigtes. Beginnt das nächste Segment mit dem erwarteten Rahmen, war es keine Lücke.
        for b in data[at.min(data.len())..]
            .chunks(BLOCK)
            .enumerate()
            .map(|(k, _)| at + k * BLOCK)
        {
            if let Some(f) = frame::read(&data[b..], mark, *nr) {
                hole = true;
                if f.stable > next {
                    return Err(Error::Corrupt(p.clone()));
                }
            }
        }
    }
    Ok(Recovered {
        index,
        next,
        segment: files.last().map_or(0, |f| f.0 + 1),
        found: files.iter().any(|f| f.1 != Ext::Tmp),
    })
}

impl Shard {
    fn open(dir: PathBuf, cfg: Config, seeds: [u64; 3], lock: Arc<File>) -> Result<Shard> {
        let (hasher, mark) = (Hasher([seeds[0], seeds[1]]), seeds[2]);
        fs::create_dir_all(&dir)?;
        let mut r = recover(&dir, &hasher, mark)?;
        for (_, _, p) in list(&dir)?.into_iter().filter(|f| f.1 == Ext::Tmp) {
            fs::remove_file(p)?;
        }
        // Ein frischer Prüfpunkt ersetzt alles Alte. So bleiben auch die Rahmen hinter einer Lücke nicht liegen,
        // deren Nummern gleich neu vergeben werden.
        if r.found {
            let mut c = Checkpoint::create(&dir, r.segment)?;
            let mut part = Buffers::new(1, PART);
            r.index.begin_walk();
            for no in 0.. {
                let (len, end) = next_part(&mut r.index, part.get_mut(0), mark, (r.segment, no), r.next);
                c.append(&part.get(0)[..len])?;
                if end {
                    break;
                }
            }
            for p in c.finish(&dir)? {
                fs::remove_file(p)?;
            }
        }
        let file = create_segment(&dir, r.segment, cfg.segment_bytes, &mut Vec::new())?;
        let mut bufs = Buffers::new(cfg.depth + 1, cfg.frame_bytes);
        let io = Io::new(cfg.backend, file, &mut bufs)?;
        let (jobs, todo) = channel();
        let (answer, done) = channel();
        let helper = std::thread::Builder::new()
            .name("ocdb-x100-help".into())
            .spawn(move || help(&dir, &cfg, &todo, &answer))?;
        let mut s = Shard {
            hasher,
            mark,
            index: r.index,
            io,
            bufs,
            free: (0..=cfg.depth).collect(),
            open: None,
            flights: VecDeque::new(),
            next: r.next,
            durable: r.next,
            segment: r.segment,
            at: 0,
            base: r.segment,
            walk: None,
            parts: (0..PARTS).map(|_| Buffers::new(1, PART)).collect(),
            checkpointing: false,
            failed: false,
            cfg,
            stats: Stats::default(),
            jobs: Some(jobs),
            done,
            spare: None,
            helper: Some(helper),
            _lock: lock,
        };
        s.order(Job::Segment(s.segment + 1));
        Ok(s)
    }

    fn order(&mut self, job: Job) {
        // Ist der Hilfsthread weg, fällt das beim nächsten Segment auf.
        if let Some(j) = &self.jobs {
            let _ = j.send(job);
        }
    }

    pub fn hash(&self, key: Key<'_>) -> u64 {
        self.hasher.hash(key)
    }

    /// Der gepackte Wert der neuesten dauerhaften Fassung.
    #[inline]
    pub fn get(&self, key: Key<'_>) -> Option<&[u8]> {
        self.get_hashed(self.hasher.hash(key), key)
    }

    #[inline]
    pub(crate) fn get_hashed(&self, hash: u64, key: Key<'_>) -> Option<&[u8]> {
        self.index.get(hash, key)
    }

    pub(crate) fn index(&self) -> &Index {
        &self.index
    }

    /// Alle lebenden Zeilen: Schlüssel und Wert.
    pub fn each(&self, mut f: impl FnMut(Key<'_>, &[u8])) {
        self.index.each(|r| f(r.key, r.value.unwrap_or_default()));
    }

    /// Merkt eine Änderung vor; `None` löscht. Dauerhaft und sichtbar ist sie, sobald [`Shard::is_durable`] es sagt.
    pub fn put(&mut self, key: Key<'_>, value: Option<&[u8]>) -> Result<Lsn> {
        if self.failed {
            return Err(Error::Failed);
        }
        if value.is_some_and(|v| v.len() > MAX_VALUE) {
            return Err(Error::Invalid);
        }
        let size = row::size(key, value);
        // Zeilen, die noch unterwegs sind, zählen mit: höchstens `depth + 1` Puffer.
        let coming = (self.flights.len() + 1) * self.cfg.frame_bytes;
        if value.is_some() && self.index.bytes() + coming + size > self.cfg.max_index_bytes {
            return Err(Error::Full);
        }
        if self
            .open
            .is_some_and(|(_, len)| HEAD + len + size > self.cfg.frame_bytes)
        {
            self.submit()?;
        }
        let (buf, len) = match self.open {
            Some(o) => o,
            None => (self.free.pop().ok_or(Error::Busy)?, 0),
        };
        row::write(&mut self.bufs.get_mut(buf)[HEAD + len..HEAD + len + size], key, value);
        self.open = Some((buf, len + size));
        Ok(Lsn(self.next))
    }

    pub fn is_durable(&self, lsn: Lsn) -> bool {
        lsn.0 < self.durable
    }

    /// Ob noch etwas unterwegs oder vorgemerkt ist.
    pub fn is_idle(&self) -> bool {
        self.open.is_none() && self.flights.is_empty()
    }

    pub fn failed(&self) -> bool {
        self.failed
    }

    /// Schickt den offenen Puffer los.
    fn submit(&mut self) -> Result<()> {
        let Some((buf, len)) = self.open else {
            return Ok(());
        };
        if self.flights.len() >= self.cfg.depth {
            return Err(Error::Busy);
        }
        let r = self.write_frame(buf, len);
        self.failed |= r.is_err();
        r
    }

    fn write_frame(&mut self, buf: usize, len: usize) -> Result<()> {
        let size = (HEAD + len).next_multiple_of(BLOCK);
        if self.at + size as u64 > self.cfg.segment_bytes {
            self.rotate()?;
        }
        frame::seal(
            self.bufs.get_mut(buf),
            len,
            self.mark,
            self.segment,
            self.next,
            self.durable,
        );
        self.io.write(&self.bufs, buf, size, self.at)?;
        self.open = None;
        self.flights.push_back(Flight {
            buf,
            len,
            size,
            done: false,
        });
        self.at += size as u64;
        self.next += 1;
        self.stats.frames += 1;
        self.stats.wal_bytes += size as u64;
        Ok(())
    }

    fn rotate(&mut self) -> Result<()> {
        self.answers()?;
        self.stats.segment_waits += u64::from(self.spare.is_none());
        while self.spare.is_none() {
            let d = self.done.recv().map_err(|_| Error::Failed)?;
            self.answer(d)?;
        }
        // Erst wenn nichts mehr unterwegs ist, darf die Datei wechseln: mit SQPOLL kann ein Auftrag noch ungelesen in
        // der Schlange stehen, und der Kern sucht seine Datei erst beim Abholen. Er schriebe sonst ins neue Segment.
        while !self.flights.is_empty() {
            self.io.wait()?;
            self.complete()?;
        }
        if let Some(f) = self.spare.take() {
            self.io.switch(f)?;
        }
        self.segment += 1;
        self.at = 0;
        let full = (self.segment - self.base) * self.cfg.segment_bytes >= self.cfg.checkpoint_bytes;
        if full && !self.checkpointing {
            (self.checkpointing, self.base) = (true, self.segment);
            self.walk = Some((self.segment, 0));
            // Nichts ist unterwegs: der Index enthält jeden Rahmen vor dem neuen Segment. Rahmen 0 hält dessen Nummer
            // fest und muss deshalb jetzt entstehen.
            self.index.begin_walk();
            self.checkpoint_part();
        }
        self.order(Job::Segment(self.segment + 1));
        Ok(())
    }

    /// Gibt den nächsten Teil des Prüfpunkts an den Hilfsthread, wenn ein Puffer frei ist.
    fn checkpoint_part(&mut self) -> bool {
        let Some((nr, no)) = self.walk else {
            return false;
        };
        let Some(mut part) = self.parts.pop() else {
            return false;
        };
        let (len, end) = next_part(&mut self.index, part.get_mut(0), self.mark, (nr, no), self.next);
        self.order(Job::Part { nr, part, len });
        self.walk = (!end).then_some((nr, no + 1));
        if end {
            self.order(Job::Finish);
        }
        true
    }

    fn answer(&mut self, d: Done) -> Result<()> {
        match d {
            Done::Part(b) => self.parts.push(b),
            Done::Segment(f) => self.spare = Some(f?),
            Done::Checkpoint(r) => {
                r?;
                self.checkpointing = false;
                self.stats.checkpoints += 1;
            }
        }
        Ok(())
    }

    fn answers(&mut self) -> Result<()> {
        while let Ok(d) = self.done.try_recv() {
            self.answer(d)?;
        }
        Ok(())
    }

    /// Nimmt fertige Rahmen an. In den Index kommen sie der Reihe nach, auch wenn ein späterer zuerst fertig war.
    fn complete(&mut self) -> Result<bool> {
        let (flights, mut bad) = (&mut self.flights, false);
        self.io.reap(|buf, result| {
            if let Some(f) = flights.iter_mut().find(|f| f.buf == buf) {
                f.done = true;
                bad |= result != f.size as i32;
            }
        });
        if bad {
            self.failed = true;
            return Err(Error::Failed);
        }
        let mut any = false;
        while self.flights.front().is_some_and(|f| f.done) {
            let Some(f) = self.flights.pop_front() else { break };
            let body = &self.bufs.get(f.buf)[HEAD..HEAD + f.len];
            self.index.apply_all(&self.hasher, body).ok_or(Error::Failed)?;
            self.free.push(f.buf);
            self.durable += 1;
            any = true;
        }
        Ok(any)
    }

    /// Ein Schritt ohne Warten: fertige Rahmen annehmen, den offenen Puffer losschicken. `true`, wenn sich etwas
    /// bewegt hat. Nach einem Fehler bestätigt die Scherbe nichts mehr.
    pub fn poll(&mut self) -> Result<bool> {
        if self.failed {
            return Err(Error::Failed);
        }
        let mut any = !self.flights.is_empty() && self.complete()?;
        if self.open.is_some() && self.flights.len() < self.cfg.depth {
            self.submit()?;
            any = true;
        }
        if self.checkpointing {
            let r = self.answers();
            self.failed |= r.is_err();
            r?;
            any |= self.checkpoint_part();
        }
        Ok(any)
    }

    /// Wartet, bis alles Vorgemerkte dauerhaft und sichtbar ist.
    pub fn commit(&mut self) -> Result<()> {
        while !self.is_idle() {
            if !self.poll()? && !self.flights.is_empty() {
                if let Err(e) = self.io.wait() {
                    self.failed = true;
                    return Err(e.into());
                }
            }
        }
        Ok(())
    }

    pub fn stats(&self) -> Stats {
        Stats {
            rows: self.index.len(),
            index_bytes: self.index.bytes(),
            ..self.stats
        }
    }

    pub fn backend(&self) -> &'static str {
        self.io.name()
    }
}

impl Drop for Shard {
    fn drop(&mut self) {
        // Der Kern liest noch aus den Puffern. Ohne seine Antwort dürfen sie nicht frei werden.
        while self.flights.iter().any(|f| !f.done) {
            if self.io.wait().is_err() {
                std::thread::yield_now();
            }
            let flights = &mut self.flights;
            self.io.reap(|buf, _| {
                if let Some(f) = flights.iter_mut().find(|f| f.buf == buf) {
                    f.done = true;
                }
            });
        }
        self.jobs = None;
        if let Some(h) = self.helper.take() {
            let _ = h.join();
        }
    }
}

/// Alle Scherben eines Ziels.
#[derive(Debug)]
pub struct Engine {
    pub(crate) shards: Vec<Shard>,
    pub(crate) hasher: Hasher,
}

fn seed() -> u64 {
    RandomState::new().hash_one(std::process::id()) | 1
}

/// Liest oder legt `META` an: Zahl der Scherben und drei Startwerte.
fn meta(root: &Path, shards: usize) -> Result<[u64; 4]> {
    let p = root.join("META");
    match fs::read(&p) {
        Ok(b) => {
            let corrupt = || Error::Corrupt(p.clone());
            let (body, crc) = b.split_at_checked(32).ok_or_else(corrupt)?;
            if crc != crc32c::crc32c(body).to_le_bytes() {
                return Err(corrupt());
            }
            Ok(std::array::from_fn(|i| {
                u64::from_le_bytes(body[i * 8..i * 8 + 8].try_into().unwrap_or_default())
            }))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let m = [shards as u64, seed(), seed(), seed()];
            let mut b: Vec<u8> = m.iter().flat_map(|n| n.to_le_bytes()).collect();
            b.extend(crc32c::crc32c(&b).to_le_bytes());
            let tmp = root.join("META.tmp");
            let mut f = File::create(&tmp)?;
            f.write_all(&b)?;
            f.sync_all()?;
            fs::rename(tmp, p)?;
            sync_dir(root)?;
            Ok(m)
        }
        Err(e) => Err(e.into()),
    }
}

impl Engine {
    /// Öffnet das Ziel, jede Scherbe in einem eigenen Thread. Die Zahl der Scherben steht im Ziel; `cfg.shards` gilt
    /// nur beim Anlegen.
    pub fn open(root: &Path, cfg: Config) -> Result<Engine> {
        let longest = HEAD + 4 + 2 * row::MAX_NAME + MAX_VALUE;
        let frame_ok = cfg.frame_bytes.is_multiple_of(BLOCK) && (longest..=1 << 20).contains(&cfg.frame_bytes);
        let sizes_ok = cfg.segment_bytes >= cfg.frame_bytes as u64 && (1..=64).contains(&cfg.depth);
        if !frame_ok || !sizes_ok || !(1..=1024).contains(&cfg.shards) {
            return Err(Error::Invalid);
        }
        fs::create_dir_all(root)?;
        let lock = File::options()
            .write(true)
            .create(true)
            .truncate(false)
            .open(root.join(".lock"))?;
        lock.try_lock().map_err(|e| match e {
            TryLockError::WouldBlock => Error::Locked,
            TryLockError::Error(e) => e.into(),
        })?;
        let lock = Arc::new(lock);
        let [n, a, b, mark] = meta(root, cfg.shards)?;
        let shards = std::thread::scope(|s| {
            let threads: Vec<_> = (0..n)
                .map(|i| {
                    let (dir, lock) = (root.join(format!("{i:04}")), Arc::clone(&lock));
                    s.spawn(move || Shard::open(dir, cfg, [a, b, mark], lock))
                })
                .collect();
            threads
                .into_iter()
                .map(|t| t.join().unwrap_or(Err(Error::Failed)))
                .collect::<Result<Vec<_>>>()
        })?;
        sync_dir(root)?;
        Ok(Engine {
            shards,
            hasher: Hasher([a, b]),
        })
    }

    pub fn shards(&self) -> &[Shard] {
        &self.shards
    }

    /// Die Scherbe, der ein Schlüssel gehört.
    pub fn shard_mut(&mut self, key: Key<'_>) -> &mut Shard {
        let n = self.shards.len();
        &mut self.shards[row::owner(self.hasher.hash(key), n)]
    }

    /// Wer selbst einen Thread je Scherbe betreibt, nimmt sie hier heraus.
    pub fn shards_mut(&mut self) -> &mut [Shard] {
        &mut self.shards
    }

    pub fn owner(&self, key: Key<'_>) -> usize {
        row::owner(self.hasher.hash(key), self.shards.len())
    }
}

#[cfg(test)]
mod tests;
