//! WAL für Einzeländerungen. Gleichzeitige Aufrufer teilen sich ein fsync (Group-Commit), und mehrere Gruppen
//! werden nebeneinander dauerhaft, jede auf ihrer eigenen Spur.
//!
//! ```text
//! .records-wal/<nr>.wal = Rahmen* Nullen*     Rahmen = Kennung, Länge, CRC32, Änderung*     ein Rahmen je fsync
//! ```
//!
//! **Spuren.** Jede Spur ist eine eigene Datei mit eigener Nummer. Solange eine frei ist, schreibt der nächste
//! Aufrufer sofort; sind alle beschäftigt, sammelt sich alles Weitere im offenen Puffer und geht gemeinsam auf die
//! erste, die frei wird. Die Platte bekommt so mehrere fsyncs zugleich. Zwischen Spuren gibt es keine Reihenfolge,
//! und es braucht keine: niemand hat eine Bestätigung, bevor sein Rahmen steht, und die höchste `seq` gewinnt.
//!
//! Auf einer Spur entsteht ein Rahmen erst, wenn der vorige gesynct ist. Nach einem Absturz kann also je Datei nur
//! der letzte beschädigt sein, und den hat niemand bestätigt bekommen. Steht hinter einem beschädigten Rahmen
//! noch ein ganzer, ist die Datei verdorben: das meldet [`read`], statt Änderungen zu verlieren.
//!
//! **Vorab belegte Dateien.** Jede neue Datei ist beim Anlegen schon mit Nullen gefüllt und gesynct (siehe
//! `allocate` in `lib.rs`). Ein Rahmen überschreibt Nullen an der Stelle, an der der vorige endete. Dadurch
//! ändert sich beim Commit weder die Dateigröße noch die Blockzuordnung, und `fdatasync` muss nur noch Daten
//! schreiben. Reicht die Datei nicht, wächst sie wie früher. Alte Rahmen können nie hinter dem Ende stehen:
//! eine Datei wird nie wiederverwendet.
//!
//! **Warum kein io_uring.** Gemessen (`tools/opencachedb/bench/V05.md`): `fdatasync` über io_uring reicht der Kernel an
//! Hilfsthreads weiter und schaffte weniger als halb so viele Commits wie dieselbe Tiefe mit Threads. Die
//! Aufrufer warten hier ohnehin in eigenen Threads.

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use crate::{table, HotError, Result};

const MAGIC: [u8; 4] = *b"oWL2";
const HEAD: usize = 12;

/// Eine Änderung. `value = None` löscht.
#[derive(Debug, PartialEq, Eq)]
pub struct Op {
    pub tenant: String,
    pub key: String,
    pub seq: u64,
    pub value: Option<Vec<u8>>,
}

fn push(out: &mut Vec<u8>, tenant: &str, key: &str, seq: u64, value: Option<&[u8]>) {
    let v = value.unwrap_or_default();
    out.extend([value.is_some().into(), tenant.len() as u8, key.len() as u8]);
    out.extend((v.len() as u16).to_le_bytes());
    out.extend(seq.to_le_bytes());
    out.extend(tenant.as_bytes());
    out.extend(key.as_bytes());
    out.extend(v);
}

/// Ausgang einer Gruppe; 0 heißt, er steht noch nicht fest.
const DURABLE: u8 = 1;
const LOST: u8 = 2;

/// Aufrufer, deren Änderungen im selben Rahmen stehen. Jede Gruppe hat ihren eigenen Wecker: ein fertiger Commit
/// weckt nur, wen er betrifft.
#[derive(Default)]
struct Group {
    /// Ändert sich nur unter der Sperre von [`State`].
    outcome: AtomicU8,
    wake: Condvar,
}

struct Lane {
    file: Arc<File>,
    /// Ende des letzten dauerhaften Rahmens. Dort setzt der nächste an, nicht am Ende der Datei.
    bytes: u64,
    busy: bool,
}

struct State {
    lanes: Vec<Lane>,
    /// Der nächste Rahmen, mit Platz für den Kopf, und wer darin steht.
    next: Vec<u8>,
    open: Arc<Group>,
    /// Leere Puffer zum Wiederverwenden, höchstens einer je Spur.
    empty: Vec<Vec<u8>>,
    /// Nach einem fehlgeschlagenen write oder fsync ist unbekannt, was auf der Platte steht.
    failed: bool,
}

/// Größere Puffer werden nach dem Schreiben freigegeben statt aufgehoben.
const KEEP_BUFFER: usize = 256 << 10;

fn lanes(files: Vec<File>) -> Vec<Lane> {
    assert!(!files.is_empty(), "mindestens eine Spur");
    let lane = |file| Lane {
        file: Arc::new(file),
        bytes: 0,
        busy: false,
    };
    files.into_iter().map(lane).collect()
}

pub struct Wal {
    state: Mutex<State>,
    /// Summe über alle Spuren und Spiegel von `State::failed`: wer nur nachsieht, stört den Commit nicht.
    bytes: AtomicU64,
    failed: AtomicBool,
}

impl Wal {
    /// Eine Spur je Datei.
    pub fn new(files: Vec<File>) -> Wal {
        let state = State {
            lanes: lanes(files),
            next: vec![0; HEAD],
            open: Arc::default(),
            empty: Vec::new(),
            failed: false,
        };
        Wal {
            state: Mutex::new(state),
            bytes: AtomicU64::new(0),
            failed: AtomicBool::new(false),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Bytes an Rahmen in den aktuellen Dateien, nicht deren Größe.
    pub fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }

    pub fn failed(&self) -> bool {
        self.failed.load(Ordering::Relaxed)
    }

    /// Hängt Änderungen eines Mandanten an und kehrt erst zurück, wenn sie dauerhaft sind. Sie stehen im
    /// selben Rahmen: nach einem Absturz sind alle da oder keine.
    pub fn append<'a>(
        &self,
        tenant: &str,
        changes: impl Iterator<Item = (&'a str, u64, Option<&'a [u8]>)>,
    ) -> Result<()> {
        let mut s = self.lock();
        if s.failed {
            return Err(HotError::WalFailed);
        }
        for (key, seq, value) in changes {
            push(&mut s.next, tenant, key, seq, value);
        }
        let mine = Arc::clone(&s.open);
        loop {
            match mine.outcome.load(Ordering::Relaxed) {
                DURABLE => return Ok(()),
                LOST => return Err(HotError::WalFailed),
                _ => {}
            }
            if Arc::ptr_eq(&mine, &s.open) {
                if s.failed {
                    return Err(HotError::WalFailed);
                }
                // Die leerste freie Spur: so füllen sich alle gleich, und keine wächst über ihre Belegung.
                let free = (0..s.lanes.len()).filter(|i| !s.lanes[*i].busy);
                if let Some(lane) = free.min_by_key(|i| s.lanes[*i].bytes) {
                    return self.commit(s, lane, &mine);
                }
            }
            s = mine.wake.wait(s).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Schreibt den offenen Puffer auf `lane`. Währenddessen sammelt sich der nächste.
    fn commit(&self, mut s: MutexGuard<'_, State>, lane: usize, mine: &Group) -> Result<()> {
        let empty = s.empty.pop().unwrap_or_else(|| vec![0; HEAD]);
        let mut frame = std::mem::replace(&mut s.next, empty);
        s.open = Arc::default();
        s.lanes[lane].busy = true;
        let (file, at) = (Arc::clone(&s.lanes[lane].file), s.lanes[lane].bytes);
        drop(s);
        let written = write_frame(&file, at, &mut frame);
        let len = frame.len() as u64;
        let mut s = self.lock();
        s.lanes[lane].busy = false;
        match written {
            Ok(()) => {
                mine.outcome.store(DURABLE, Ordering::Relaxed);
                s.lanes[lane].bytes += len;
                self.bytes.fetch_add(len, Ordering::Relaxed);
                if frame.capacity() <= KEEP_BUFFER && s.empty.len() < s.lanes.len() {
                    frame.truncate(HEAD);
                    s.empty.push(frame);
                }
                // Die Spur ist frei: einer aus der wartenden Gruppe übernimmt sie, die anderen schlafen weiter.
                s.open.wake.notify_one();
            }
            Err(_) => {
                mine.outcome.store(LOST, Ordering::Relaxed);
                s.failed = true;
                self.failed.store(true, Ordering::Relaxed);
                // Wer noch auf eine Spur wartet, bekommt keine mehr. Andere Spuren melden ihr Ergebnis selbst.
                s.open.wake.notify_all();
            }
        }
        drop(s);
        mine.wake.notify_all();
        Ok(written?)
    }

    /// Ab jetzt in neue Dateien. Der Aufrufer schließt gleichzeitige [`Wal::append`] aus.
    pub fn switch(&self, files: Vec<File>) {
        self.lock().lanes = lanes(files);
        self.bytes.store(0, Ordering::Relaxed);
    }
}

/// Schreibt den Rahmen an die Stelle `at` und synct nur Daten. Ohne `O_APPEND`: Wo der Rahmen hingehört,
/// weiß allein der Zähler, nicht das Dateiende.
fn write_frame(file: &File, at: u64, frame: &mut [u8]) -> io::Result<()> {
    let len = u32::try_from(frame.len() - HEAD).map_err(io::Error::other)?;
    let crc = crc32fast::hash(&frame[HEAD..]);
    frame[..4].copy_from_slice(&MAGIC);
    frame[4..8].copy_from_slice(&len.to_le_bytes());
    frame[8..HEAD].copy_from_slice(&crc.to_le_bytes());
    file.write_all_at(frame, at)?;
    file.sync_data()
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    b[at..at + 4].iter().rev().fold(0, |n, x| n << 8 | u32::from(*x))
}

/// Inhalt des Rahmens am Anfang von `b`, wenn er ganz und unbeschädigt ist.
fn frame(b: &[u8]) -> Option<&[u8]> {
    if b.len() < HEAD || b[..4] != MAGIC {
        return None;
    }
    let body = b[HEAD..].get(..u32_at(b, 4) as usize)?;
    (crc32fast::hash(body) == u32_at(b, 8)).then_some(body)
}

fn ops(mut b: &[u8], out: &mut Vec<Op>) -> Option<()> {
    while !b.is_empty() {
        let (head, rest) = b.split_at_checked(13)?;
        let (tenant, rest) = rest.split_at_checked(head[1].into())?;
        let (key, rest) = rest.split_at_checked(head[2].into())?;
        let (value, rest) = rest.split_at_checked(u16::from_le_bytes([head[3], head[4]]).into())?;
        out.push(Op {
            tenant: std::str::from_utf8(tenant).ok()?.to_owned(),
            key: std::str::from_utf8(key).ok()?.to_owned(),
            seq: u64::from_le_bytes(head[5..13].try_into().ok()?),
            value: (head[0] != 0).then(|| value.to_vec()),
        });
        b = rest;
    }
    Some(())
}

/// Alle dauerhaften Änderungen einer Datei in Schreibreihenfolge. Ein abgerissenes Ende zählt nicht.
pub fn read(path: &Path) -> Result<Vec<Op>> {
    table::regular(path)?;
    let bytes = std::fs::read(path)?;
    let (mut rest, mut out) = (&bytes[..], Vec::new());
    let corrupt = || HotError::Corrupt(path.to_owned());
    while let Some(body) = frame(rest) {
        ops(body, &mut out).ok_or_else(corrupt)?;
        rest = &rest[HEAD + body.len()..];
    }
    // Die vorab belegten Nullen hinter dem letzten Byte enthalten keinen Rahmen: sie nicht abzusuchen spart bei
    // 4 MiB Datei Millisekunden je Aufruf.
    let used = rest.iter().rposition(|b| *b != 0).map_or(0, |i| i + 1);
    if (1..used).any(|i| frame(&rest[i..]).is_some()) {
        return Err(corrupt());
    }
    Ok(out)
}

#[cfg(test)]
mod fuzz;

#[cfg(test)]
mod tests {
    use super::*;

    struct Dir(std::path::PathBuf);

    impl Dir {
        fn new(name: &str) -> Dir {
            let p = std::env::temp_dir().join(format!("ocdb-wal-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&p).unwrap();
            Dir(p)
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Eine Datei, wie `allocate` in `lib.rs` sie anlegt: `size` Nullen.
    fn zeroed(path: &Path, size: usize) -> File {
        std::fs::write(path, vec![0u8; size]).unwrap();
        std::fs::OpenOptions::new().write(true).open(path).unwrap()
    }

    /// Wer eine Bestätigung hat, findet seine Änderung in der Datei, auch wenn ein anderer geschrieben
    /// hat. Der `kill -9`-Test trifft dieses kurze Fenster nur zufällig.
    #[test]
    fn a_confirmed_change_is_already_in_the_file() {
        for lanes in [1, 3, 8] {
            let d = Dir::new(&format!("confirmed-{lanes}"));
            let paths: Vec<_> = (0..lanes).map(|i| d.0.join(format!("{i}.wal"))).collect();
            let wal = Wal::new(paths.iter().map(|p| zeroed(p, 1 << 18)).collect());
            let found = |seq| paths.iter().any(|p| read(p).unwrap().iter().any(|o| o.seq == seq));
            std::thread::scope(|s| {
                for w in 0..8u64 {
                    let (wal, found) = (&wal, &found);
                    s.spawn(move || {
                        for n in 0..60 {
                            let seq = w * 1000 + n;
                            wal.append("t", [("k", seq, Some(&b"v"[..]))].into_iter()).unwrap();
                            assert!(found(seq), "{seq} fehlt");
                        }
                    });
                }
            });
            let mut seqs: Vec<u64> = paths.iter().flat_map(|p| read(p).unwrap()).map(|o| o.seq).collect();
            seqs.sort_unstable();
            let all: Vec<u64> = (0..8).flat_map(|w| (0..60).map(move |n| w * 1000 + n)).collect();
            assert_eq!(seqs, all, "jede Änderung genau einmal");
            // Überschrieben, nicht angehängt: die Dateien sind so groß wie vorher, und hinter den Rahmen stehen
            // weiter nur Nullen.
            let mut used = 0;
            for p in &paths {
                let file = std::fs::read(p).unwrap();
                assert_eq!(file.len(), 1 << 18);
                used += file.iter().rposition(|b| *b != 0).map_or(0, |i| i + 1);
            }
            assert_eq!(used as u64, wal.bytes());
        }
    }

    /// Ein einzelner Schreiber füllt alle Spuren gleich; sonst wüchse eine über ihre Belegung hinaus.
    #[test]
    fn lanes_fill_evenly() {
        let d = Dir::new("even");
        let paths: Vec<_> = (0..4).map(|i| d.0.join(format!("{i}.wal"))).collect();
        let wal = Wal::new(paths.iter().map(|p| zeroed(p, 1 << 16)).collect());
        for seq in 0..40 {
            wal.append("t", [("k", seq, Some(&b"v"[..]))].into_iter()).unwrap();
        }
        assert!(paths.iter().all(|p| read(p).unwrap().len() == 10));
    }

    /// Fällt eine Spur aus, bleibt Bestätigtes auf den anderen bestätigt, und danach geht auf keiner mehr etwas.
    #[test]
    fn one_failed_lane_stops_them_all() {
        let d = Dir::new("lane");
        let (good, bad) = (d.0.join("good.wal"), d.0.join("bad.wal"));
        std::fs::write(&bad, b"").unwrap();
        let wal = Wal::new(vec![zeroed(&good, 1 << 16), File::open(&bad).unwrap()]);
        let confirmed = Mutex::new(Vec::new());
        std::thread::scope(|s| {
            for w in 0..8u64 {
                let (wal, confirmed) = (&wal, &confirmed);
                s.spawn(move || {
                    for seq in (w * 100)..(w * 100 + 50) {
                        if wal.append("t", [("k", seq, None)].into_iter()).is_ok() {
                            confirmed.lock().unwrap().push(seq);
                        }
                    }
                });
            }
        });
        assert!(wal.failed());
        assert!(wal.append("t", [("k", 1, None)].into_iter()).is_err());
        let there: Vec<u64> = read(&good).unwrap().iter().map(|o| o.seq).collect();
        assert!(confirmed.into_inner().unwrap().iter().all(|seq| there.contains(seq)));
    }

    /// Eine zu kleine Datei wächst, statt dass das Schreiben scheitert, und die Zähler stimmen weiter.
    #[test]
    fn a_log_longer_than_its_pre_allocation_keeps_growing() {
        let d = Dir::new("grows");
        let path = d.0.join("1.wal");
        let wal = Wal::new(vec![zeroed(&path, 100)]);
        for seq in 0..50 {
            wal.append("t", [("k", seq, Some(&b"value"[..]))].into_iter()).unwrap();
        }
        assert_eq!(read(&path).unwrap().len(), 50);
        assert_eq!(wal.bytes(), std::fs::metadata(&path).unwrap().len());
    }

    /// Nullen hinter dem letzten Rahmen sind kein Schaden. Ein abgerissener Rahmen davor auch nicht, wohl aber
    /// ein beschädigter vor einem ganzen.
    #[test]
    fn zeros_after_the_last_frame_are_no_damage_but_a_gap_in_the_middle_is() {
        let d = Dir::new("zeros");
        let path = d.0.join("1.wal");
        let wal = Wal::new(vec![zeroed(&path, 1 << 16)]);
        let mut ends = Vec::new();
        for seq in 0..3 {
            wal.append("t", [("k", seq, Some(&b"v"[..]))].into_iter()).unwrap();
            ends.push(wal.bytes() as usize);
        }
        let whole = std::fs::read(&path).unwrap();
        assert_eq!(read(&path).unwrap().len(), 3);
        // Letzter Rahmen halb: es bleiben zwei, und der Nullrest dahinter stört nicht.
        let mut torn = whole.clone();
        torn[ends[2] - 4..ends[2]].fill(0);
        std::fs::write(&path, &torn).unwrap();
        assert_eq!(read(&path).unwrap().iter().map(|o| o.seq).collect::<Vec<_>>(), [0, 1]);
        // Mittlerer Rahmen beschädigt, der dritte ganz: das ist verdorben.
        let mut bad = whole;
        bad[ends[0] + 14] ^= 1;
        std::fs::write(&path, &bad).unwrap();
        assert!(matches!(read(&path), Err(HotError::Corrupt(_))));
    }

    #[test]
    fn a_failed_write_confirms_nobody_and_stops_the_log() {
        let d = Dir::new("failed");
        let path = d.0.join("1.wal");
        std::fs::write(&path, b"").unwrap();
        let wal = Wal::new(vec![File::open(&path).unwrap()]); // Nur lesbar.
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| assert!(wal.append("t", [("k", 1, None)].into_iter()).is_err()));
            }
        });
        assert!(wal.failed());
        assert!(matches!(
            wal.append("t", [("k", 2, None)].into_iter()),
            Err(HotError::WalFailed)
        ));
    }
}
