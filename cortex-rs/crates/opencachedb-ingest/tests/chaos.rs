//! Chaos: viele Schreiber, Leser, Löscher und Verdichter zugleich; SIGKILL zu zufälligen Zeiten; kaputte
//! WAL-Enden; eine Platte, die nicht mitkommt. Länger laufen lassen:
//!
//! ```text
//! OCDB_CHAOS_KILLS=300 OCDB_CHAOS_SECS=60 cargo test --release -p opencachedb-ingest --test chaos
//! ```
//!
//! Ein gescheiterter Lauf nennt seinen Startwert; `OCDB_CHAOS_SEED` wiederholt die Auswahl.

mod common;
#[path = "../examples/ocdb-chaos.rs"]
mod victim;

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use common::*;
use opencachedb_ingest::*;
use victim::ROWS;

fn seed() -> u64 {
    let clock = std::time::SystemTime::UNIX_EPOCH.elapsed().unwrap().as_nanos() as u64;
    let s = env("OCDB_CHAOS_SEED", clock) | 1;
    println!("OCDB_CHAOS_SEED={s}");
    s
}

fn wait_until(what: &str, f: impl Fn() -> bool) {
    let end = Instant::now() + Duration::from_secs(60);
    while !f() {
        assert!(Instant::now() < end, "nach 60 s noch nicht: {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Paketnummern eines Standes. `None`: eine Datei wurde inzwischen gelöscht. Halbe und doppelte Pakete
/// sowie Zeilen eines anderen Mandanten scheitern hier.
fn packets(s: &Snapshot, tenant: i64, tenants: i64) -> Option<BTreeSet<i64>> {
    let mut all: Vec<i64> = s.hot.iter().flat_map(|h| times(&h.rows)).collect();
    for f in &s.files {
        let file = match File::open(&f.path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
            r => r.unwrap(),
        };
        all.extend(read_open(file).iter().flat_map(times));
    }
    let n = all.len();
    all.sort_unstable();
    all.dedup();
    assert_eq!(all.len(), n, "Zeile doppelt");
    let found: BTreeSet<i64> = all.iter().map(|ts| ts / ROWS).collect();
    assert_eq!(found.len() * ROWS as usize, n, "halbes Paket");
    assert!(
        found.iter().all(|p| p % tenants == tenant),
        "Zeile beim falschen Mandanten"
    );
    Some(found)
}

/// 48 Schreiber, 32 Leser, 4 Löscher und Dauerverdichten über 120 Mandanten. Für jedes Paket steht fest, wann
/// es bestätigt und wann sein Mandant gelöscht wurde; danach muss genau das Richtige übrig sein.
#[test]
fn many_writers_readers_erasers_and_merges_at_once() {
    const TENANTS: i64 = 120;
    const WRITERS: i64 = 48;
    const READERS: i64 = 32;
    let (t, seed) = (TempDir::new(), seed());
    let cfg = victim::config();
    let ing = Ingestor::open(&t.0, cfg).unwrap();
    let id = |i: i64| tenant(&format!("t{i}"));
    let until = Instant::now() + Duration::from_secs(env("OCDB_CHAOS_SECS", 6));
    let going = || Instant::now() < until;
    let clock = AtomicU64::new(1);
    let tick = || clock.fetch_add(1, Ordering::SeqCst);
    let (written, erased, slowest) = (Mutex::new(Vec::new()), Mutex::new(Vec::new()), AtomicU64::new(0));
    let (reads, retries, merges) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    std::thread::scope(|s| {
        for w in 0..WRITERS {
            let (ing, written) = (&ing, &written);
            s.spawn(move || {
                let mut mine = Vec::new();
                for p in (w..).step_by(WRITERS as usize) {
                    if !going() {
                        break;
                    }
                    let (mut batch, start) = (victim::packet(p), tick());
                    // Ein Teil über den Weg, der nie wartet.
                    let ticket = loop {
                        if p % 3 != 0 {
                            break ing.submit(&id(p % TENANTS), batch).unwrap();
                        }
                        match ing.try_submit(&id(p % TENANTS), batch) {
                            Ok(t) => break t,
                            Err(r) => {
                                assert!(matches!(r.error, IngestError::Full), "{}", r.error);
                                batch = r.events;
                                std::thread::yield_now();
                            }
                        }
                    };
                    ticket.wait().unwrap();
                    mine.push((p, start, tick()));
                }
                written.lock().unwrap().extend(mine);
            });
        }
        for r in 0..READERS {
            let (ing, reads, retries) = (&ing, &reads, &retries);
            s.spawn(move || {
                let mut rng = Rng(seed ^ (r as u64 + 1) << 32);
                while going() {
                    let t = rng.below(TENANTS as u64) as i64;
                    let ok = packets(&ing.snapshot(&id(t)), t, TENANTS).is_some();
                    (if ok { reads } else { retries }).fetch_add(1, Ordering::Relaxed);
                    std::thread::sleep(Duration::from_millis(1)); // Sonst hungern auf vier Kernen die Schreiber.
                }
            });
        }
        for e in 0..4 {
            let (ing, erased, slowest) = (&ing, &erased, &slowest);
            s.spawn(move || {
                let mut rng = Rng(seed ^ (e + 100) << 40);
                while going() {
                    let t = rng.below(TENANTS as u64) as i64;
                    let (start, since) = (tick(), Instant::now());
                    ing.erase(&id(t)).unwrap();
                    slowest.fetch_max(since.elapsed().as_millis() as u64, Ordering::Relaxed);
                    erased.lock().unwrap().push((t, start, tick()));
                }
            });
        }
        s.spawn(|| {
            while going() {
                ing.compact().unwrap();
                merges.fetch_add(1, Ordering::Relaxed);
            }
        });
    });
    assert_eq!(ing.background_error(), None);
    let (written, erased) = (written.into_inner().unwrap(), erased.into_inner().unwrap());
    let check = |ing: &Ingestor| {
        let mut n = 0;
        for t in 0..TENANTS {
            let found = packets(&ing.snapshot(&id(t)), t, TENANTS).expect("Datei fehlt in Ruhe");
            let erases = || erased.iter().filter(|e| e.0 == t);
            for &(p, start, end) in written.iter().filter(|w| w.0 % TENANTS == t) {
                if erases().any(|e| e.1 > end) {
                    assert!(!found.contains(&p), "Paket {p} überlebt das Löschen");
                } else if !erases().any(|e| e.2 > start) {
                    assert!(found.contains(&p), "bestätigtes Paket {p} fehlt");
                }
            }
            n += found.len();
        }
        n
    };
    let left = check(&ing);
    ing.compact().unwrap();
    assert_eq!(check(&ing), left);
    drop(ing);
    assert_eq!(check(&Ingestor::open(&t.0, quiet()).unwrap()), left);
    println!(
        "{} Pakete, {} Löschungen (längste {} ms), {} Verdichtungen, {} Lesungen, {} Lesungen neu begonnen, {left} Pakete übrig",
        written.len(),
        erased.len(),
        slowest.into_inner(),
        merges.into_inner(),
        reads.into_inner(),
        retries.into_inner()
    );
    assert!(!written.is_empty() && !erased.is_empty());
}

/// Kein eigener Test, sondern der Kindprozess für `random_kill_9_keeps_exactly_what_was_confirmed`.
#[test]
#[ignore = "Kindprozess"]
fn victim_child() {
    let Some(root) = std::env::var_os("OCDB_CRASH_ROOT") else {
        return;
    };
    let load = victim::Load {
        first: env("OCDB_CRASH_FROM", 0) as i64,
        tenants: 24,
        writers: 32,
        erasers: 2,
        time: Duration::from_secs(3600),
    };
    victim::run(Path::new(&root), &load);
}

/// Was der Kindprozess vor seinem Tod gemeldet hat, in der Reihenfolge der Meldungen.
#[derive(Default)]
struct Log {
    sent: BTreeMap<i64, usize>,
    acked: BTreeMap<i64, usize>,
    /// Mandant, Beginn, Ende.
    erased: Vec<(i64, usize, Option<usize>)>,
}

fn kill_after(root: &Path, first: i64, wait_open: bool, delay: Duration) -> Log {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["victim_child", "--exact", "--ignored", "--nocapture"])
        .env("OCDB_CRASH_ROOT", root)
        .env("OCDB_CRASH_FROM", first.to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let mut log = Log::default();
    let mut take = |at: usize, line: std::io::Result<String>| -> bool {
        // Ohne Punkt ist die Zeile abgeschnitten. Die erste hängt hinter der Ausgabe des Testrahmens.
        let line = line.unwrap_or_default();
        let Some(line) = line.strip_suffix('.') else {
            return false;
        };
        let line = line.rsplit("... ").next().unwrap();
        let Some((what, nr)) = line.split_once(' ') else {
            return line == "O";
        };
        let Ok(nr) = nr.parse::<i64>() else { return false };
        match what {
            "S" => drop(log.sent.insert(nr, at)),
            "A" => drop(log.acked.insert(nr, at)),
            "e" => log.erased.push((nr, at, None)),
            "E" => {
                // Zwei Löscher können denselben Mandanten treffen; der ältere Beginn ist die schwächere Aussage.
                let open = log.erased.iter_mut().find(|e| e.0 == nr && e.2.is_none());
                open.expect("Ende ohne Beginn").2 = Some(at);
            }
            _ => {}
        }
        false
    };
    let mut at = 0;
    if wait_open {
        for line in lines.by_ref() {
            at += 1;
            if take(at, line) {
                break;
            }
        }
    }
    let killer = std::thread::spawn(move || {
        std::thread::sleep(delay);
        child.kill().unwrap();
        let out = child.wait_with_output().unwrap();
        // Vorher von selbst gestorben? Dann war es ein Fehler und kein Absturz.
        assert_eq!(out.status.code(), None, "{}", String::from_utf8_lossy(&out.stderr));
    });
    for line in lines {
        at += 1;
        take(at, line);
    }
    killer.join().unwrap();
    log
}

/// Alles hinter der Marke hat nie jemand bestätigt bekommen: es darf beliebig kaputt sein.
fn break_the_tail(root: &Path, rng: &mut Rng) -> bool {
    let (_, nr, pos) = durable(root);
    let log = segments(root).pop().unwrap();
    if !log.ends_with(format!("{nr:016x}.wal")) {
        return false; // Tod zwischen neuem Segment und neuer Marke.
    }
    let f = OpenOptions::new().read(true).write(true).open(&log).unwrap();
    let len = f.metadata().unwrap().len();
    match rng.below(4) {
        0 => f.set_len(pos + rng.below(len.saturating_sub(pos) + 1)).unwrap(),
        1 => {
            let junk: Vec<u8> = (0..1 + rng.below(5000)).map(|_| rng.below(256) as u8).collect();
            f.write_all_at(&junk, pos).unwrap();
        }
        // Der Anfang eines echten Rahmens, mitten darin abgerissen.
        2 => {
            let mut head = vec![0u8; 24 + rng.below(400) as usize];
            f.read_at(&mut head, 1024.min(pos)).unwrap();
            f.write_all_at(&head, pos).unwrap();
        }
        _ => {
            for _ in 0..8 {
                let at = pos + rng.below(4096);
                f.write_all_at(&[rng.below(256) as u8], at).unwrap();
            }
        }
    }
    true
}

/// Ein umgekipptes Byte vor der Marke muss auffallen. Danach wird es zurückgestellt.
fn damage_is_noticed(root: &Path, rng: &mut Rng) {
    let (_, nr, pos) = durable(root);
    let log = root.join(WAL_DIR).join(format!("{nr:016x}.wal"));
    let f = OpenOptions::new().read(true).write(true).open(&log).unwrap();
    let mut len = [0u8; 4];
    f.read_exact_at(&mut len, 16).unwrap();
    let start = (24 + u64::from(u32::from_le_bytes(len))).next_multiple_of(64);
    let at = if pos > start {
        start + rng.below(pos - start)
    } else {
        rng.below(20)
    };
    let mut byte = [0u8; 1];
    f.read_exact_at(&mut byte, at).unwrap();
    f.write_all_at(&[byte[0] ^ 0x10], at).unwrap();
    let r = Ingestor::open(root, quiet());
    assert!(
        matches!(r, Err(IngestError::Corrupt(_))),
        "Schaden bei {at} von {pos} blieb unbemerkt"
    );
    f.write_all_at(&byte, at).unwrap();
}

/// SIGKILL zu zufälligen Zeiten, auch mitten im Wiederanlauf, danach ein kaputtes WAL-Ende. Immer auf denselben
/// Daten. Bestätigtes ist genau einmal da, Gelöschtes bleibt weg, und ein unterbrochenes Löschen gilt ganz
/// oder gar nicht.
#[test]
fn random_kill_9_keeps_exactly_what_was_confirmed() {
    let (t, seed) = (TempDir::new(), seed());
    let mut rng = Rng(seed);
    let kills = env("OCDB_CHAOS_KILLS", 25);
    const TENANTS: i64 = 24;
    // Was nach dem letzten Öffnen da war. Es gilt als bestätigt.
    let mut before: Vec<BTreeSet<i64>> = vec![BTreeSet::new(); TENANTS as usize];
    let (mut acks, mut erases, mut cut) = (0, 0, 0);
    let mut hit = BTreeMap::<&str, u64>::new();
    for round in 0..kills {
        let first = (round as i64 + 1) * 10_000_000;
        let early = rng.below(6) == 0;
        let delay = Duration::from_micros(rng.below(if early { 30_000 } else { 250_000 }));
        let log = kill_after(&t.0, first, !early, delay);
        acks += log.acked.len();
        erases += log.erased.iter().filter(|e| e.2.is_some()).count();
        cut += log.erased.iter().filter(|e| e.2.is_none()).count();

        // Wo hat es getroffen? Und: unter ihrem Namen ist jede Datei ganz, noch vor jedem Aufräumen.
        let names = |d: &Path| -> Vec<String> {
            let list = fs::read_dir(d).into_iter().flatten();
            list.map(|e| e.unwrap().file_name().into_string().unwrap()).collect()
        };
        let mut saw = |what, yes: bool| *hit.entry(what).or_default() += u64::from(yes);
        let (mut half, mut merged) = (false, false);
        for i in 0..TENANTS {
            let dir = t.0.join(format!("t{i}")).join(TABLE_DIR);
            half |= names(&dir).iter().any(|n| n.ends_with(".tmp"));
            merged |= names(&dir)
                .iter()
                .any(|n| n.ends_with(".parquet") && n[1..17] != n[18..34]);
            for f in parquet_files(&t.0, &format!("t{i}")) {
                let rows: usize = read(&f).iter().map(|b| b.num_rows()).sum();
                assert_eq!(rows % ROWS as usize, 0, "halbe Datei {}", f.display());
            }
        }
        if fs::read(t.0.join(WAL_DIR).join("durable")).is_ok_and(|b| b.len() == 20) && !segments(&t.0).is_empty() {
            saw("halbe Parquet-Datei als .tmp", half);
            saw("verdichtete Datei neben kleinen", merged);
            saw("mehrere WAL-Segmente", segments(&t.0).len() > 1);
            saw(
                "WAL-Wechsel",
                names(&t.0.join(WAL_DIR)).iter().any(|n| n == "next.spare"),
            );
            saw("Wiederanlauf", early);
            if round % 4 == 3 {
                damage_is_noticed(&t.0, &mut rng);
                saw("Schaden vor der Marke erkannt", true);
            }
            saw("WAL-Ende zerstört", break_the_tail(&t.0, &mut rng));
        }

        let ing = Ingestor::open(&t.0, quiet()).unwrap();
        let mut now = Vec::new();
        for i in 0..TENANTS {
            let found = packets(&ing.snapshot(&tenant(&format!("t{i}"))), i, TENANTS).unwrap();
            let ctx = |p: i64| format!("Paket {p} von t{i}, Runde {round}, OCDB_CHAOS_SEED={seed}");
            let old = &before[i as usize];
            for p in found.iter().filter(|p| !old.contains(p)) {
                assert!(log.sent.contains_key(p), "nie abgegeben: {}", ctx(*p));
            }
            let erases: Vec<_> = log.erased.iter().filter(|e| e.0 == i).collect();
            let open = erases.iter().filter(|e| e.2.is_none()).map(|e| e.1).min();
            let confirmed = old.iter().map(|p| (*p, 0, 0));
            let confirmed = confirmed.chain(
                log.acked
                    .iter()
                    .filter(|(p, _)| *p % TENANTS == i)
                    .map(|(p, a)| (*p, log.sent[p], *a)),
            );
            let mut undecided = BTreeSet::new();
            for (p, sent, acked) in confirmed {
                let there = found.contains(&p);
                if erases.iter().any(|e| e.2.is_some() && e.1 > acked) {
                    assert!(!there, "überlebt das Löschen: {}", ctx(p));
                } else if erases.iter().any(|e| e.2.is_some_and(|end| end > sent)) {
                    // Gleichzeitig abgegeben und gelöscht: beides ist richtig.
                } else if open.is_none() {
                    assert!(there, "verloren: {}", ctx(p));
                } else if open.is_some_and(|o| o > acked) {
                    undecided.insert(there);
                }
            }
            assert!(
                undecided.len() < 2,
                "halb gelöscht: t{i}, Runde {round}, OCDB_CHAOS_SEED={seed}"
            );
            now.push(found);
        }
        // Noch einmal öffnen ändert nichts, auch nicht nach Flush und Verdichten.
        if round % 3 == 0 {
            ing.compact().unwrap();
        }
        drop(ing);
        if round % 3 != 2 {
            let ing = Ingestor::open(&t.0, quiet()).unwrap();
            for i in 0..TENANTS {
                let found = packets(&ing.snapshot(&tenant(&format!("t{i}"))), i, TENANTS).unwrap();
                assert_eq!(found, now[i as usize], "zweites Öffnen: t{i}, OCDB_CHAOS_SEED={seed}");
            }
        }
        before = now;
    }
    println!("{kills} Abstürze, {acks} bestätigte Pakete, {erases} Löschungen, {cut} unterbrochen");
    println!("getroffen: {hit:?}");
    assert!(acks > 0 && erases > 0);
}

/// Auch wenn Parquet beim Schließen noch hängt: angenommen heißt, es steht danach im WAL.
#[test]
fn closing_with_a_stalled_disk_keeps_every_accepted_batch() {
    let t = TempDir::new();
    let a = tenant("a");
    let ing = Ingestor::open(&t.0, every_batch_its_own_segment()).unwrap();
    let stalled = Stalled::new(&t.0, "a", put(&ing, "a", events(0, 10)));
    // Bis der Schreiber selbst vor dem Flush wartet; der Rest liegt dann im Puffer.
    for i in 1..4 {
        put(&ing, "a", events(i * 10, 10));
    }
    let tickets: Vec<_> = (4..60).map(|i| ing.submit(&a, events(i * 10, 10)).unwrap()).collect();
    drop(ing);
    for ticket in tickets {
        ticket.wait().unwrap();
    }
    drop(stalled);
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    assert_eq!(all_times(&ing.snapshot(&a)), (0..600).collect::<Vec<_>>());
}

fn copy(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for e in fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let target = to.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy(&e.path(), &target);
        } else {
            fs::copy(e.path(), &target).unwrap();
        }
    }
}

/// Stirbt der Prozess, während die Dateien eines gelöschten Mandanten verschwinden, macht das nächste Öffnen
/// weiter. Der Grabstein im WAL darf also erst nach ihnen gehen.
#[test]
fn an_erase_cut_off_while_deleting_files_is_finished_by_the_next_open() {
    let t = TempDir::new();
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    for i in 0..8 {
        put(&ing, "a", events(i * 10, 10));
        ing.flush().unwrap();
    }
    // Ordner lassen sich nicht wie Dateien löschen: das Aufräumen bleibt mittendrin stecken.
    let blockers: Vec<_> = (0..16)
        .map(|i| t.0.join("a").join(TABLE_DIR).join(format!("blockade-{i}")))
        .collect();
    blockers.iter().for_each(|b| fs::create_dir(b).unwrap());
    let crashed = TempDir::new();
    std::thread::scope(|s| {
        let erase = s.spawn(|| ing.erase(&tenant("a")));
        wait_until("Löschen steckt fest", || ing.background_error().is_some());
        assert!(!parquet_files(&t.0, "a").is_empty(), "Blockade kam zu spät");
        copy(&t.0, &crashed.0); // Was nach einem SIGKILL jetzt auf der Platte stünde.
        blockers.iter().for_each(|b| fs::remove_dir(b).unwrap());
        erase.join().unwrap().unwrap();
    });
    assert!(parquet_files(&t.0, "a").is_empty());
    for b in fs::read_dir(crashed.0.join("a").join(TABLE_DIR)).unwrap() {
        let _ = fs::remove_dir(b.unwrap().path());
    }
    let ing = Ingestor::open(&crashed.0, quiet()).unwrap();
    assert_eq!(
        all_times(&ing.snapshot(&tenant("a"))),
        [0; 0],
        "Gelöschtes ist wieder da"
    );
    ing.erase(&tenant("x")).unwrap(); // Wartet, bis das Aufräumen davor durch ist.
    assert!(parquet_files(&crashed.0, "a").is_empty());
}

/// `compact_files: 1` ist erlaubt. Eine einzelne Datei ersetzt sich aber nicht selbst.
#[test]
fn a_single_file_is_never_merged_with_itself() {
    let t = TempDir::new();
    let cfg = Config {
        compact_files: 1,
        delete_grace: Duration::ZERO,
        ..churn()
    };
    let ing = Ingestor::open(&t.0, cfg).unwrap();
    put(&ing, "a", events(0, 10));
    ing.flush().unwrap();
    std::thread::sleep(Duration::from_millis(300));
    drop(ing);
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    assert_eq!(all_times(&ing.snapshot(&tenant("a"))), (0..10).collect::<Vec<_>>());
}

/// Ein fehlendes WAL-Segment ist nie der Rest eines Absturzes. Still weiterzumachen hieße, Bestätigtes zu verlieren.
#[test]
fn a_missing_segment_is_an_error() {
    // Hält Parquet an, damit mehrere Segmente liegen bleiben.
    let filled = || {
        let t = TempDir::new();
        let ing = Ingestor::open(&t.0, every_batch_its_own_segment()).unwrap();
        let stalled = Stalled::new(&t.0, "a", put(&ing, "a", events(0, 10)));
        for i in 1..3 {
            put(&ing, "a", events(i * 10, 10));
        }
        drop(ing);
        drop(stalled);
        t
    };
    for from_the_end in [0, 1] {
        let t = filled();
        let log = segments(&t.0);
        assert!(log.len() >= 3, "nur {} Segmente", log.len());
        fs::remove_file(&log[log.len() - 1 - from_the_end]).unwrap();
        assert!(
            matches!(Ingestor::open(&t.0, quiet()), Err(IngestError::Corrupt(_))),
            "Segment {from_the_end} vom Ende fehlt unbemerkt"
        );
    }
}

/// `Duration::MAX` heißt "nie" und darf keinen Thread mit einem Überlauf beenden.
#[test]
fn endless_intervals_work() {
    let t = TempDir::new();
    let cfg = Config {
        flush_interval: Duration::MAX,
        delete_grace: Duration::MAX,
        ..Config::default()
    };
    let ing = Ingestor::open(&t.0, cfg).unwrap();
    for i in 0..3 {
        put(&ing, "a", events(i * 10, 10));
        ing.flush().unwrap();
    }
    ing.compact().unwrap();
    put(&ing, "a", events(30, 10));
    assert_eq!(all_times(&ing.snapshot(&tenant("a"))), (0..40).collect::<Vec<_>>());
}
