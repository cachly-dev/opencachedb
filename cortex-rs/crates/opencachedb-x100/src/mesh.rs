//! Ein Thread je Kern. Jeder bedient seine Scherbe und führt zugleich das Programm des Aufrufers aus.
//!
//! Gehört ein Schlüssel einem anderen Kern, geht die Anfrage dorthin und die Antwort zurück. Was in einem Durchlauf
//! für denselben Kern anfällt, reist in einem Paket: geteilt wird je Paket ein Zeiger, nicht je Anfrage ein Atomic.
//!
//! ```text
//! Anfrage = Kennung u32 | Art u32 | Hash u64 | Zeile          Antwort = Kennung u32 | Länge oder Art u32 | Wert
//! ```

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::index::GROUP;
use crate::row::{self, Hasher, Key};
use crate::shard::{Engine, Lsn, Shard};
use crate::spsc::{ring, Consumer, Producer};
use crate::Error;

const GET: u32 = 0;
const PUT: u32 = 1;
const ASK: usize = 16;

const NONE: u32 = u32::MAX;
const DURABLE: u32 = u32::MAX - 1;
const FULL: u32 = u32::MAX - 2;
const FAILED: u32 = u32::MAX - 3;
const INVALID: u32 = u32::MAX - 4;

/// So viele leere Durchläufe, bis ein Kern den Prozessor abgibt.
const SPINS: u32 = 64;

/// Größe eines Paketpuffers. Wächst er doch einmal, behält er seine neue Größe.
const PACKET: usize = 16 << 10;
/// So viele leere Puffer hebt ein Kern je Nachbar auf.
const KEPT: usize = 64;

/// Leere Puffer. Sie wandern mit den Paketen von Kern zu Kern und werden nie freigegeben, solange der Vorrat reicht.
///
/// Das ist mehr als eine Ersparnis: Wer Speicher freigibt oder vergrößert, den ein anderer Thread belegt hat, nimmt in
/// glibc die Sperre von dessen Arena. Im ersten Profil waren das 22 % der Zeit, also genau der Mutex zwischen den
/// Kernen, den es hier nicht geben soll.
#[derive(Debug, Default)]
struct Pool(Vec<Vec<u8>>);

impl Pool {
    fn take(&mut self) -> Vec<u8> {
        self.0.pop().unwrap_or_else(|| Vec::with_capacity(PACKET))
    }
    fn give(&mut self, mut b: Vec<u8>, cores: usize) {
        if self.0.len() < KEPT * cores {
            b.clear();
            self.0.push(b);
        }
    }
}

/// Antwort auf eine Anfrage.
#[derive(Debug)]
pub enum Reply<'a> {
    /// Der gepackte Wert, oder `None`, wenn es die Zeile nicht gibt.
    Value(Option<&'a [u8]>),
    /// Die Änderung ist dauerhaft und sichtbar.
    Durable,
    /// Die Änderung gilt nicht als bestätigt.
    Error(Error),
}

enum Message {
    Ask(Vec<u8>),
    Answer(Vec<u8>),
}

struct Peer {
    tx: Producer<Message>,
    rx: Consumer<Message>,
}

/// Nimmt Anfragen an und sammelt sie je Zielkern.
#[derive(Debug)]
pub struct Outbox {
    hasher: Hasher,
    ask: Vec<Vec<u8>>,
    waiting: usize,
}

impl Outbox {
    #[inline]
    fn send(&mut self, token: u32, kind: u32, key: Key<'_>, value: Option<&[u8]>) {
        let hash = self.hasher.hash(key);
        let to = row::owner(hash, self.ask.len());
        let b = &mut self.ask[to];
        b.extend_from_slice(&token.to_le_bytes());
        b.extend_from_slice(&kind.to_le_bytes());
        b.extend_from_slice(&hash.to_le_bytes());
        row::push(b, key, value);
        self.waiting += 1;
    }

    /// Fragt nach einer Zeile. `token` kommt mit der Antwort zurück.
    #[inline]
    pub fn get(&mut self, token: u32, key: Key<'_>) {
        self.send(token, GET, key, None);
    }

    /// Ersetzt eine Zeile, oder löscht sie mit `None`.
    #[inline]
    pub fn put(&mut self, token: u32, key: Key<'_>, value: Option<&[u8]>) {
        // Ein zu langer Wert passt nicht in die Zeile: der Kern des Schlüssels lehnt die Anfrage ab.
        if value.is_some_and(|v| v.len() > row::MAX_VALUE) {
            self.send(token, INVALID, key, None);
        } else {
            self.send(token, PUT, key, value);
        }
    }

    /// Anfragen ohne Antwort.
    pub fn waiting(&self) -> usize {
        self.waiting
    }
}

/// Ein Kern im laufenden [`Mesh`].
pub struct Core<'a> {
    id: usize,
    shard: &'a mut Shard,
    out: Outbox,
    /// Verbindung zu jedem anderen Kern; `None` für sich selbst.
    peers: Vec<Option<Peer>>,
    /// Pakete je Herkunft und wie weit das erste schon bearbeitet ist.
    inbox: Vec<(VecDeque<Vec<u8>>, usize)>,
    answers: Vec<Vec<u8>>,
    /// Angekommene Antworten.
    ready: Vec<Vec<u8>>,
    /// Änderungen, die auf ihren Rahmen warten, in der Reihenfolge der Rahmen.
    pending: VecDeque<(Lsn, u32, u32)>,
    pool: Pool,
    idle: u32,
    /// Nur im Leerlauf gelesen: ein anderer Kern ist abgestürzt und antwortet nie mehr.
    broken: &'a AtomicBool,
}

impl std::fmt::Debug for Core<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Core({}, {:?})", self.id, self.shard)
    }
}

fn answer(out: &mut Vec<u8>, token: u32, kind: u32) {
    out.extend_from_slice(&token.to_le_bytes());
    out.extend_from_slice(&kind.to_le_bytes());
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap_or_default())
}

/// Zerlegt die Anfrage bei `at`: Kennung, Art, Hash, Zeile.
#[inline]
fn question(b: &[u8], at: usize) -> (u32, u32, u64, row::Row<'_>) {
    let hash = u64::from_le_bytes(b[at + 8..at + ASK].try_into().unwrap_or_default());
    let row = row::parse(&b[at + ASK..]).expect("Anfrage eines anderen Kerns");
    (u32_at(b, at), u32_at(b, at + 4), hash, row)
}

impl Core<'_> {
    pub fn id(&self) -> usize {
        self.id
    }

    pub fn out(&mut self) -> &mut Outbox {
        &mut self.out
    }

    pub fn shard(&self) -> &Shard {
        self.shard
    }

    /// Bearbeitet Pakete aus `from`. Hört auf, wenn die Scherbe keinen Puffer mehr frei hat.
    ///
    /// Je [`GROUP`] Anfragen in drei Schritten: erst alle Plätze der Tabelle in den Cache holen, dann alle Zeilen,
    /// dann antworten. So wartet der Kern auf viele Speicherzugriffe zugleich statt auf einen nach dem anderen.
    fn serve(&mut self, from: usize) -> bool {
        let cores = self.inbox.len();
        let (queue, start) = &mut self.inbox[from];
        let out = &mut self.answers[from];
        let mut any = false;
        while let Some(b) = queue.front() {
            while *start < b.len() {
                let (mut group, mut n, mut at) = ([(0, 0); GROUP], 0, *start);
                while n < GROUP && at < b.len() {
                    let (_, _, hash, r) = question(b, at);
                    self.shard.index().prefetch_slot(hash);
                    group[n] = (at, hash);
                    n += 1;
                    at += ASK + r.bytes.len();
                }
                for &(_, hash) in &group[..n] {
                    self.shard.index().prefetch_row(hash);
                }
                for &(at, _) in &group[..n] {
                    let (token, kind, hash, r) = question(b, at);
                    match kind {
                        GET => match self.shard.get_hashed(hash, r.key) {
                            Some(v) => {
                                answer(out, token, v.len() as u32);
                                out.extend_from_slice(v);
                            }
                            None => answer(out, token, NONE),
                        },
                        PUT => match self.shard.put(r.key, r.value) {
                            Ok(lsn) => self.pending.push_back((lsn, from as u32, token)),
                            Err(Error::Busy) => {
                                *start = at;
                                return any;
                            }
                            Err(Error::Full) => answer(out, token, FULL),
                            Err(_) => answer(out, token, FAILED),
                        },
                        _ => answer(out, token, INVALID),
                    }
                    any = true;
                }
                *start = at;
            }
            *start = 0;
            if let Some(b) = queue.pop_front() {
                self.pool.give(b, cores);
            }
        }
        any
    }

    /// Ein Durchlauf: Pakete annehmen, Scherbe bedienen, Pakete losschicken. Ruft `f` für jede Antwort auf eigene
    /// Anfragen auf; aus `f` heraus darf gleich weitergefragt werden. Gibt die Zahl der Antworten zurück.
    pub fn poll(&mut self, mut f: impl FnMut(&mut Outbox, u32, Reply<'_>)) -> usize {
        let (me, cores) = (self.id, self.inbox.len());
        let mut any = false;
        for (from, p) in self.peers.iter_mut().enumerate() {
            while let Some(m) = p.as_mut().and_then(|p| p.rx.pop()) {
                any = true;
                match m {
                    Message::Ask(b) => self.inbox[from].0.push_back(b),
                    Message::Answer(b) => self.ready.push(b),
                }
            }
        }
        if !self.out.ask[me].is_empty() {
            let b = std::mem::replace(&mut self.out.ask[me], self.pool.take());
            self.inbox[me].0.push_back(b);
        }
        for from in 0..self.inbox.len() {
            any |= self.serve(from);
        }
        match self.shard.poll() {
            Ok(moved) => {
                any |= moved;
                while let Some(&(lsn, from, token)) = self.pending.front() {
                    if !self.shard.is_durable(lsn) {
                        break;
                    }
                    answer(&mut self.answers[from as usize], token, DURABLE);
                    self.pending.pop_front();
                }
            }
            Err(_) => {
                for (_, from, token) in self.pending.drain(..) {
                    answer(&mut self.answers[from as usize], token, FAILED);
                }
            }
        }
        for (to, p) in self.peers.iter_mut().enumerate() {
            let Some(p) = p else { continue };
            for (b, wrap) in [
                (&mut self.answers[to], Message::Answer as fn(Vec<u8>) -> Message),
                (&mut self.out.ask[to], Message::Ask),
            ] {
                if b.is_empty() {
                    continue;
                }
                let full = std::mem::replace(b, self.pool.take());
                // Ist der Ring voll, wächst das Paket bis zum nächsten Durchlauf weiter.
                if let Err(Message::Ask(back) | Message::Answer(back)) = p.tx.push(wrap(full)) {
                    self.pool.give(std::mem::replace(b, back), cores);
                }
            }
        }
        if !self.answers[me].is_empty() {
            let b = std::mem::replace(&mut self.answers[me], self.pool.take());
            self.ready.push(b);
        }
        let mut n = 0;
        for i in 0..self.ready.len() {
            let b = std::mem::take(&mut self.ready[i]);
            let mut at = 0;
            while at < b.len() {
                let (token, kind) = (u32_at(&b, at), u32_at(&b, at + 4));
                at += 8;
                let reply = match kind {
                    NONE => Reply::Value(None),
                    DURABLE => Reply::Durable,
                    FULL => Reply::Error(Error::Full),
                    FAILED => Reply::Error(Error::Failed),
                    INVALID => Reply::Error(Error::Invalid),
                    len => {
                        at += len as usize;
                        Reply::Value(Some(&b[at - len as usize..at]))
                    }
                };
                self.out.waiting -= 1;
                n += 1;
                f(&mut self.out, token, reply);
            }
            self.pool.give(b, cores);
        }
        self.ready.clear();
        if any || n > 0 {
            self.idle = 0;
        } else {
            self.idle += 1;
            if self.idle >= SPINS {
                assert!(!self.broken.load(Ordering::Relaxed), "ein anderer Kern ist abgestürzt");
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
        n
    }
}

/// Bindet den Thread an einen Kern. Scheitert das, etwa in einem engen Container, läuft er eben frei.
fn pin(cpu: usize) {
    // SAFETY: `set` ist eine genullte Maske der richtigen Größe, und `cpu` liegt darin.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if cpu < libc::CPU_SETSIZE as usize {
            libc::CPU_SET(cpu, &mut set);
            libc::sched_setaffinity(0, std::mem::size_of_val(&set), &set);
        }
    }
}

/// Führt ein Programm auf allen Kernen zugleich aus.
#[derive(Debug)]
pub struct Mesh;

struct Alarm<'a>(&'a AtomicBool);

impl Drop for Alarm<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Ordering::Relaxed);
        }
    }
}

impl Mesh {
    /// Startet je Scherbe einen Thread und ruft dort `f` auf. Danach bedient jeder Kern die anderen weiter, bis alle
    /// fertig sind und alles Geschriebene dauerhaft ist. Stürzt ein Kern ab, stürzen alle ab.
    pub fn run<R: Send>(engine: &mut Engine, f: impl Fn(&mut Core<'_>) -> R + Sync) -> Vec<R> {
        let n = engine.shards.len();
        let mut peers: Vec<Vec<Option<Peer>>> = (0..n).map(|_| (0..n).map(|_| None).collect()).collect();
        for (a, b) in (0..n).flat_map(|a| (0..a).map(move |b| (a, b))) {
            let ((atx, brx), (btx, arx)) = (ring(), ring());
            peers[a][b] = Some(Peer { tx: atx, rx: arx });
            peers[b][a] = Some(Peer { tx: btx, rx: brx });
        }
        let (finished, broken) = (AtomicUsize::new(0), AtomicBool::new(false));
        let hasher = engine.hasher;
        std::thread::scope(|s| {
            let threads: Vec<_> = engine
                .shards
                .iter_mut()
                .zip(peers)
                .enumerate()
                .map(|(id, (shard, peers))| {
                    let (f, finished, broken) = (&f, &finished, &broken);
                    s.spawn(move || {
                        let _alarm = Alarm(broken);
                        pin(id);
                        let mut core = Core {
                            id,
                            shard,
                            out: Outbox {
                                hasher,
                                ask: (0..n).map(|_| Vec::with_capacity(PACKET)).collect(),
                                waiting: 0,
                            },
                            peers,
                            inbox: (0..n).map(|_| (VecDeque::new(), 0)).collect(),
                            answers: (0..n).map(|_| Vec::with_capacity(PACKET)).collect(),
                            ready: Vec::new(),
                            pending: VecDeque::new(),
                            pool: Pool::default(),
                            idle: 0,
                            broken,
                        };
                        let r = f(&mut core);
                        while core.out.waiting > 0 {
                            core.poll(|_, _, _| ());
                        }
                        finished.fetch_add(1, Ordering::AcqRel);
                        while finished.load(Ordering::Acquire) < n {
                            core.poll(|_, _, _| ());
                        }
                        r
                    })
                })
                .collect();
            threads
                .into_iter()
                .map(|t| t.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Backend, Config};

    fn engine(name: &str) -> (std::path::PathBuf, Engine) {
        let d = std::env::temp_dir().join(format!("ocdb-x100-mesh-{name}-{}", std::process::id()));
        let cfg = Config {
            shards: 4,
            backend: Backend::Auto,
            frame_bytes: 64 << 10,
            segment_bytes: 1 << 20,
            checkpoint_bytes: 4 << 20,
            ..Config::default()
        };
        let e = Engine::open(&d, cfg).unwrap();
        (d, e)
    }

    /// Jeder Kern schreibt, liest und löscht eigene Schlüssel, die auf allen Kernen liegen. Jede Anfrage bekommt
    /// genau ihre Antwort, und wer eine Bestätigung hat, liest danach seine letzte Fassung.
    #[test]
    fn every_request_gets_its_own_answer_and_clients_read_their_writes() {
        const CLIENTS: usize = 200;
        const ROUNDS: usize = 120;
        let (d, mut e) = engine("answers");
        let value = |core: usize, client: usize, round: usize| {
            let n = (core * 31 + client * 7 + round * 13) % 400;
            (round % 5 != 4).then(|| format!("{core}/{client}/{round}/{}", "x".repeat(n)).into_bytes())
        };
        Mesh::run(&mut e, |core| {
            let me = core.id();
            let ids: Vec<String> = (0..CLIENTS).map(|c| format!("{me}-{c}")).collect();
            let mut step = vec![0usize; CLIENTS];
            let ask = |out: &mut Outbox, c: usize, step: usize| {
                let key = Key::new("t", &ids[c]).unwrap();
                match step % 2 {
                    0 => out.put(c as u32, key, value(me, c, step / 2).as_deref()),
                    _ => out.get(c as u32, key),
                }
            };
            for c in 0..CLIENTS {
                ask(core.out(), c, 0);
            }
            while core.out().waiting() > 0 {
                core.poll(|out, c, reply| {
                    let c = c as usize;
                    match (step[c] % 2, reply) {
                        (0, Reply::Durable) => {}
                        (1, Reply::Value(v)) => assert_eq!(v, value(me, c, step[c] / 2).as_deref()),
                        (_, r) => panic!("{r:?}"),
                    }
                    step[c] += 1;
                    if step[c] < 2 * ROUNDS {
                        ask(out, c, step[c]);
                    }
                });
            }
            assert!(step.iter().all(|s| *s == 2 * ROUNDS));
        });
        let last = |core, c| (0..ROUNDS).rev().map(|r| value(core, c, r)).next().unwrap();
        for core in 0..4 {
            for c in 0..CLIENTS {
                let id = format!("{core}-{c}");
                let key = Key::new("t", &id).unwrap();
                assert_eq!(e.shard_mut(key).get(key), last(core, c).as_deref());
            }
        }
        drop(e);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn a_crashed_core_stops_the_others_and_bad_values_are_refused() {
        let (d, mut e) = engine("crash");
        let long = vec![0; row::MAX_VALUE + 1];
        Mesh::run(&mut e, |core| {
            core.out().put(1, Key::new("t", "k").unwrap(), Some(&long));
            while core.poll(|_, _, r| assert!(matches!(r, Reply::Error(Error::Invalid)))) == 0 {}
        });
        let crash = std::panic::AssertUnwindSafe(|| {
            Mesh::run(&mut e, |core| {
                assert!(core.id() != 2, "mit Absicht");
                while core.poll(|_, _, _| ()) == 0 {}
            })
        });
        assert!(std::panic::catch_unwind(crash).is_err());
        drop(e);
        std::fs::remove_dir_all(d).unwrap();
    }
}
