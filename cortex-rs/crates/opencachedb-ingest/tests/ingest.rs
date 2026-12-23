//! Verhalten von Schreiben, Hot-Tier, Verdichten und Wiederanlauf, geprüft durch Zurücklesen.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use arrow_array::cast::AsArray;
use arrow_array::types::{Int64Type, UInt64Type};
use arrow_array::RecordBatch;
use common::*;
use opencachedb_ingest::*;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

/// Öffnet ein Ziel, das eben noch offen war. `kill_9_loses_and_doubles_nothing` startet nebenher Prozesse;
/// zwischen fork und exec halten sie die Sperre dieses Prozesses kurz mit.
fn reopen(root: &Path, cfg: Config) -> Ingestor {
    for _ in 0..200 {
        match Ingestor::open(root, cfg) {
            Err(IngestError::Locked) => std::thread::sleep(Duration::from_millis(10)),
            r => return r.unwrap(),
        }
    }
    panic!("bleibt gesperrt");
}

#[test]
fn bad_tenants_are_refused() {
    let long = "a".repeat(129);
    for bad in [
        "", " ", "\t", ".", "..", ".hidden", "a/b", "/etc", "a\\b", "a\0", "../x", "a'--", "a*", "a b", "ä", &long,
    ] {
        assert!(
            matches!(TenantId::new(bad), Err(IngestError::InvalidTenant)),
            "{bad:?} wurde angenommen"
        );
    }
    assert_eq!(TenantId::new("t-1_x.y").unwrap().as_str(), "t-1_x.y");
}

/// Jeder Wert kommt aus dem Hot-Tier, aus dem WAL und aus Parquet genauso zurück.
#[test]
fn every_value_survives_memory_wal_and_parquet() {
    let t = TempDir::new();
    let mut e = events(7, 2);
    e[1] = UsageEvent {
        event: EventKind::Credit,
        query_hash: None,
        hit: None,
        latency_us: None,
        prevented_tokens: Some(u64::MAX),
        prevented_error: Some(true),
        ..e[1].clone()
    };
    let check = |b: &RecordBatch| {
        assert_eq!(times(b), [7, 8]);
        let text = |c: &str| -> Vec<_> { b[c].as_string::<i32>().iter().map(|v| v.map(str::to_owned)).collect() };
        assert_eq!(text("event"), [Some("query".to_owned()), Some("credit".into())]);
        assert_eq!(text("query_hash"), [Some("00000007".to_owned()), None]);
        assert_eq!(b["hit"].as_boolean().iter().collect::<Vec<_>>(), [Some(false), None]);
        assert_eq!(
            b["prevented_error"].as_boolean().iter().collect::<Vec<_>>(),
            [None, Some(true)]
        );
        let num = |c: &str| -> Vec<_> { b[c].as_primitive::<UInt64Type>().iter().collect() };
        assert_eq!(num("latency_us"), [Some(21), None]);
        assert_eq!(num("cost_tokens"), [None, None]);
        assert_eq!(num("prevented_tokens"), [None, Some(u64::MAX)]);
    };
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    assert_eq!(put(&ing, "a", e).rows, 2);
    check(&ing.snapshot(&tenant("a")).hot[0].rows);
    drop(ing);
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    ing.flush().unwrap();
    let s = ing.snapshot(&tenant("a"));
    assert_eq!((s.hot.len(), s.files.len(), s.rows()), (0, 1, 2));
    let b = &read(&s.files[0].path)[0];
    check(b);
    assert!(b["tenant_id"].as_string::<i32>().iter().all(|v| v == Some("a")));
}

#[test]
fn limits_are_enforced() {
    let t = TempDir::new();
    let bad = [
        Config {
            queue_batches: 0,
            ..quiet()
        },
        Config { max_rows: 0, ..quiet() },
        Config {
            segment_bytes: 0,
            ..quiet()
        },
        Config {
            commit_batches: 0,
            ..quiet()
        },
        Config {
            flush_threads: 0,
            ..quiet()
        },
        Config {
            compact_files: 0,
            ..quiet()
        },
        Config {
            max_file_rows: 0,
            ..quiet()
        },
    ];
    for c in bad {
        assert!(matches!(Ingestor::open(&t.0, c), Err(IngestError::InvalidConfig)));
    }
    let ing = Ingestor::open(&t.0, Config { max_rows: 3, ..quiet() }).unwrap();
    let a = tenant("a");
    assert!(matches!(ing.submit(&a, vec![]), Err(IngestError::EmptyBatch)));
    assert!(matches!(ing.submit(&a, events(0, 4)), Err(IngestError::TooLarge)));
    let mut long = events(0, 1);
    long[0].query_hash = Some("x".repeat(MAX_HASH_BYTES + 1));
    assert!(matches!(ing.submit(&a, long.clone()), Err(IngestError::TooLarge)));
    assert!(matches!(
        ing.try_submit(&a, long),
        Err(Rejected {
            error: IngestError::TooLarge,
            ..
        })
    ));
    assert_eq!(ing.snapshot(&a).rows(), 0);
    put(&ing, "a", events(0, 3));
}

#[test]
fn columns_go_in_without_a_copy_and_only_with_the_right_schema() {
    let t = TempDir::new();
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    let a = tenant("a");
    put(&ing, "a", events(0, 100));
    let rows = ing.snapshot(&a).hot[0].rows.clone();
    ing.submit_columns(&tenant("b"), rows.clone()).unwrap().wait().unwrap();
    let there = ing.snapshot(&tenant("b")).hot[0].rows.clone();
    assert_eq!(rows, there);
    let address = |b: &RecordBatch| b["ts_ms"].as_primitive::<Int64Type>().values().as_ptr();
    assert_eq!(address(&rows), address(&there), "Spalte wurde kopiert");
    let wrong = rows.project(&[0, 1]).unwrap();
    assert!(matches!(ing.submit_columns(&a, wrong), Err(IngestError::Schema)));
    assert!(matches!(
        ing.submit_columns(&a, rows.slice(0, 0)),
        Err(IngestError::EmptyBatch)
    ));
}

/// Ein Ausschnitt aus einem größeren Paket muss im WAL als genau dieser Ausschnitt stehen.
#[test]
fn a_slice_of_columns_is_replayed_as_that_slice() {
    let t = TempDir::new();
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    put(&ing, "a", events(0, 1000));
    let part = ing.snapshot(&tenant("a")).hot[0].rows.slice(333, 77);
    ing.submit_columns(&tenant("b"), part.clone()).unwrap().wait().unwrap();
    drop(ing);
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    ing.flush().unwrap();
    let s = ing.snapshot(&tenant("b"));
    let b = &read(&s.files[0].path)[0];
    assert_eq!(b.project(&(1..11).collect::<Vec<_>>()).unwrap(), part);
}

/// Schreiber, Leser und ständiges Umschichten: jeder Stand enthält nur ganze Pakete, verliert nie eine
/// bestätigte Zeile und zählt keine doppelt.
#[test]
fn snapshots_stay_exact_while_segments_flush_and_merge() {
    const PRODUCERS: i64 = 4;
    const BATCHES: i64 = 60;
    const ROWS: i64 = 200;
    let t = TempDir::new();
    let ing = Ingestor::open(&t.0, churn()).unwrap();
    let names = ["a", "b", "c"];
    let (stop, seen) = (AtomicBool::new(false), AtomicU64::new(0));
    std::thread::scope(|s| {
        for n in names {
            let (ing, stop, seen) = (&ing, &stop, &seen);
            s.spawn(move || {
                let mut last = 0;
                while !stop.load(Ordering::Relaxed) {
                    let now = all_times(&ing.snapshot(&tenant(n)));
                    assert_eq!(now.len() as i64 % ROWS, 0, "halbes Paket");
                    assert!(now.len() >= last, "Zeilen verschwunden");
                    assert!(now.windows(2).all(|w| w[0] < w[1]), "Zeile doppelt");
                    last = now.len();
                    seen.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
        let producers: Vec<_> = (0..PRODUCERS)
            .map(|p| {
                let ing = &ing;
                s.spawn(move || {
                    for b in 0..BATCHES {
                        let nr = p * BATCHES + b;
                        let name = names[nr as usize % 3];
                        let before = ing.snapshot(&tenant(name)).rows();
                        put(ing, name, events(nr * ROWS, ROWS));
                        // Bestätigt heißt sichtbar, sofort und ohne Zutun.
                        assert!(ing.snapshot(&tenant(name)).rows() >= before + ROWS as usize);
                    }
                })
            })
            .collect();
        let ok = producers.into_iter().all(|p| p.join().is_ok());
        stop.store(true, Ordering::Relaxed);
        assert!(ok);
    });
    assert!(seen.into_inner() > 0);
    ing.compact().unwrap();
    assert_eq!(ing.background_error(), None);
    let mut all = Vec::new();
    for (i, n) in names.iter().enumerate() {
        let s = ing.snapshot(&tenant(n));
        assert_eq!((s.hot.len(), s.files.len()), (0, 1), "nicht verdichtet");
        let ts = all_times(&s);
        assert!(
            ts.iter().all(|v| (v / ROWS) % 3 == i as i64),
            "Zeile beim falschen Mandanten"
        );
        all.extend(ts);
    }
    all.sort_unstable();
    assert_eq!(all, (0..PRODUCERS * BATCHES * ROWS).collect::<Vec<_>>());
}

#[test]
fn compacted_files_are_sorted_compressed_and_prunable() {
    let t = TempDir::new();
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    // Zeitlich durcheinander, damit nur echtes Sortieren besteht.
    for part in [3, 0, 2, 1] {
        put(&ing, "a", events(part * 20_000, 20_000));
        ing.flush().unwrap();
    }
    ing.compact().unwrap();
    let s = ing.snapshot(&tenant("a"));
    let [f] = &s.files[..] else {
        panic!("{} Dateien", s.files.len())
    };
    let ts: Vec<i64> = read(&f.path).iter().flat_map(times).collect();
    assert_eq!(ts, (0..80_000).collect::<Vec<_>>());
    let r = ParquetRecordBatchReaderBuilder::try_new(File::open(&f.path).unwrap()).unwrap();
    let groups = r.metadata().row_groups();
    assert_eq!(groups.len(), 80_000usize.div_ceil(ROW_GROUP_ROWS));
    let mut last = -1;
    for g in groups {
        let (tenants, times) = (g.column(0), g.column(1));
        assert!(matches!(times.compression(), parquet::basic::Compression::ZSTD(_)));
        assert!(tenants.dictionary_page_offset().is_some());
        let own = tenants.statistics().unwrap();
        assert_eq!(
            (own.min_bytes_opt(), own.max_bytes_opt()),
            (Some(&b"a"[..]), Some(&b"a"[..]))
        );
        let zone = times.statistics().unwrap();
        let at = |b: Option<&[u8]>| i64::from_le_bytes(b.unwrap().try_into().unwrap());
        assert!(at(zone.min_bytes_opt()) > last, "Zonen überlappen");
        last = at(zone.max_bytes_opt());
    }
}

/// Ersetzte Dateien bleiben für ältere Leser liegen und verschwinden nach der Schonfrist.
#[test]
fn replaced_files_outlive_the_merge_by_the_grace_period() {
    let t = TempDir::new();
    let cfg = Config {
        delete_grace: Duration::from_millis(400),
        ..quiet()
    };
    let ing = Ingestor::open(&t.0, cfg).unwrap();
    for i in 0..3 {
        put(&ing, "a", events(i * 10, 10));
        ing.flush().unwrap();
    }
    let before = ing.snapshot(&tenant("a"));
    ing.compact().unwrap();
    assert_eq!(all_times(&before).len(), 30, "alter Stand ist nicht mehr lesbar");
    std::thread::sleep(Duration::from_millis(1500));
    assert_eq!(parquet_files(&t.0, "a").len(), 1);
}

#[test]
fn tiny_batches_do_not_pile_up_in_memory() {
    let t = TempDir::new();
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    let tickets: Vec<_> = (0..2000)
        .map(|i| ing.submit(&tenant("a"), events(i, 1)).unwrap())
        .collect();
    assert!(tickets.into_iter().all(|t| t.wait().is_ok()));
    let s = ing.snapshot(&tenant("a"));
    assert!(s.hot.len() <= 13, "{} Stücke", s.hot.len());
    assert_eq!(all_times(&s), (0..2000).collect::<Vec<_>>());
}

/// Kommt Parquet nicht nach, ist nach wenigen Paketen Schluss, egal wie schnell die Platte ist. Nichts geht verloren.
#[test]
fn a_full_queue_pushes_back_and_returns_the_batch() {
    let t = TempDir::new();
    let a = tenant("a");
    let cfg = Config {
        queue_batches: 3,
        ..every_batch_its_own_segment()
    };
    let ing = Ingestor::open(&t.0, cfg).unwrap();
    let stalled = Stalled::new(&t.0, "a", put(&ing, "a", events(0, 10)));
    let (mut tickets, mut nr) = (Vec::new(), 1);
    let start = Instant::now();
    // Seit wann abgewiesen wird, obwohl Parquet nachweislich steht.
    let mut full = None;
    while full.is_none_or(|f: Instant| f.elapsed() < Duration::from_millis(300)) {
        assert!(start.elapsed() < Duration::from_secs(60), "kein Rückstau");
        let batch = events(nr * 10, 10);
        match ing.try_submit(&a, batch.clone()) {
            Ok(ticket) => {
                tickets.push(ticket);
                nr += 1;
                full = None;
            }
            Err(r) => {
                assert!(matches!(r.error, IngestError::Full));
                assert_eq!(r.events, batch, "abgewiesenes Paket kommt nicht unverändert zurück");
                if ing.background_error().is_some() {
                    full.get_or_insert_with(Instant::now);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
    // Ein Segment in Arbeit, zwei wartende, eines vor der Tür, dazu der Puffer, höchstens je eine Gruppe.
    assert!(nr <= 1 + 6 * 3, "{nr} Pakete trotz stehender Platte");
    drop(stalled);
    for ticket in tickets {
        ticket.wait().unwrap();
    }
    ing.flush().unwrap();
    assert_eq!(ing.background_error(), None);
    assert_eq!(all_times(&ing.snapshot(&a)), (0..nr * 10).collect::<Vec<_>>());
}

#[test]
fn only_one_writer_per_folder() {
    let t = TempDir::new();
    let first = Ingestor::open(&t.0, quiet()).unwrap();
    assert!(matches!(Ingestor::open(&t.0, quiet()), Err(IngestError::Locked)));
    drop(first);
    Ingestor::open(&t.0, quiet()).unwrap();
}

#[cfg(unix)]
#[test]
fn symlinks_are_refused() {
    let t = TempDir::new();
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    put(&ing, "b", events(0, 1));
    ing.flush().unwrap();
    std::os::unix::fs::symlink(t.0.join("b"), t.0.join("a")).unwrap();
    assert!(matches!(
        ing.submit(&tenant("a"), events(0, 1)),
        Err(IngestError::Symlink(_))
    ));
    drop(ing);
    assert!(matches!(Ingestor::open(&t.0, quiet()), Err(IngestError::Symlink(_))));
    let wal = TempDir::new();
    std::os::unix::fs::symlink(&t.0, wal.0.join(WAL_DIR)).unwrap();
    assert!(matches!(Ingestor::open(&wal.0, quiet()), Err(IngestError::Symlink(_))));
}

/// Jedes Byte unter dem Ziel, auch in wiederverwendeten Segmenten.
fn holds(dir: &Path, needle: &[u8]) -> bool {
    fs::read_dir(dir).unwrap().any(|e| {
        let p = e.unwrap().path();
        if p.is_dir() {
            holds(&p, needle)
        } else {
            fs::read(&p).unwrap().windows(needle.len()).any(|w| w == needle)
        }
    })
}

#[test]
fn erase_leaves_no_byte_behind_and_spares_the_neighbour() {
    let t = TempDir::new();
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    let secret = |i| UsageEvent {
        query_hash: Some("GEHEIMNIS-VON-A".into()),
        ..event(i)
    };
    // Segmente liegen lassen, die sofort wiederverwendet werden, plus eine Datei und offene Zeilen.
    for i in 0..4 {
        put(&ing, "a", vec![secret(i)]);
        put(&ing, "b", events(i, 1));
        ing.flush().unwrap();
    }
    put(&ing, "a", vec![secret(9)]);
    put(&ing, "b", events(9, 1));
    // Hinterlassenschaft der alten Ingestion, eine Datei je Paket.
    let old = ing.snapshot(&tenant("a")).files[0].path.clone();
    fs::copy(
        &old,
        old.with_file_name("1766000000000-00000000000000aa-00000001.parquet"),
    )
    .unwrap();
    assert!(holds(&t.0, b"GEHEIMNIS-VON-A"));

    ing.erase(&tenant("a")).unwrap();
    assert!(!holds(&t.0, b"GEHEIMNIS-VON-A"));
    assert!(parquet_files(&t.0, "a").is_empty());
    assert_eq!(ing.snapshot(&tenant("a")).rows(), 0);
    assert_eq!(all_times(&ing.snapshot(&tenant("b"))), [0, 1, 2, 3, 9]);

    // Neue Zeilen desselben Mandanten zählen wieder, die alten kommen auch nach Neustart nicht zurück.
    put(&ing, "a", events(20, 5));
    drop(ing);
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    assert_eq!(all_times(&ing.snapshot(&tenant("a"))), [20, 21, 22, 23, 24]);
}

/// Der Rest eines halb geschriebenen Rahmens fliegt raus, alles davor bleibt.
#[test]
fn a_torn_tail_is_cut_off() {
    let t = TempDir::new();
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    put(&ing, "a", events(0, 10));
    let log = segments(&t.0).pop().unwrap();
    let end = durable(&t.0);
    put(&ing, "a", events(10, 10));
    drop(ing);
    // Zweites Paket halb zerstören und die Marke zurücksetzen, als wäre es nie bestätigt worden.
    let mut bytes = fs::read(&log).unwrap();
    bytes[end.2 as usize + 200] ^= 1;
    fs::write(&log, bytes).unwrap();
    fs::write(t.0.join(WAL_DIR).join("durable"), end.0).unwrap();
    for _ in 0..2 {
        let ing = Ingestor::open(&t.0, quiet()).unwrap();
        assert_eq!(all_times(&ing.snapshot(&tenant("a"))), (0..10).collect::<Vec<_>>());
    }
}

/// Ein gekipptes Bit im unbestätigten Ende, an vielen Stellen und durch den ganzen Weg: das Öffnen meldet
/// den Schnitt, jede bestätigte Zeile beider Mandanten ist da, und danach nimmt das WAL wieder an.
#[test]
fn a_flipped_bit_at_the_end_is_cut_and_reported() {
    let base = TempDir::new();
    let small = Config {
        segment_bytes: 256 << 10,
        ..quiet()
    };
    let ing = Ingestor::open(&base.0, small).unwrap();
    put(&ing, "a", events(0, 50));
    put(&ing, "b", events(100, 50));
    let log = segments(&base.0).pop().unwrap();
    let (mark, _, from) = durable(&base.0);
    put(&ing, "a", events(50, 50));
    let to = durable(&base.0).2;
    drop(ing);
    let whole = fs::read(&log).unwrap();
    let nr = u64::from_str_radix(log.file_stem().unwrap().to_str().unwrap(), 16).unwrap();
    for i in 0..40 {
        let t = TempDir::new();
        let dir = t.0.join(WAL_DIR);
        fs::create_dir(&dir).unwrap();
        // Als wäre der Prozess vor der Quittung für das dritte Paket gestorben.
        fs::write(dir.join("durable"), &mark).unwrap();
        let mut bytes = whole.clone();
        bytes[(from + (to - from - 1) * i / 39) as usize] ^= 1 << (i % 8);
        fs::write(dir.join(log.file_name().unwrap()), bytes).unwrap();
        let ing = reopen(&t.0, small);
        let r = ing.recovery().expect("nicht gemeldet");
        assert_eq!((r.segment, r.kept), (nr, from));
        assert_eq!(all_times(&ing.snapshot(&tenant("a"))), (0..50).collect::<Vec<_>>());
        assert_eq!(all_times(&ing.snapshot(&tenant("b"))), (100..150).collect::<Vec<_>>());
        put(&ing, "a", events(50, 50));
        drop(ing);
        let ing = reopen(&t.0, small);
        assert_eq!(ing.recovery(), None, "schon beim ersten Mal repariert");
        assert_eq!(all_times(&ing.snapshot(&tenant("a"))), (0..100).collect::<Vec<_>>());
    }
}

/// Wiederverwendete Segmente enthalten hinter dem Ende alte Rahmen. Das ist kein Schaden.
#[test]
fn leftovers_of_a_reused_segment_are_not_reported() {
    let t = TempDir::new();
    let small = Config {
        segment_bytes: 16 << 10,
        ..quiet()
    };
    for round in 0..6 {
        let ing = reopen(&t.0, small);
        assert_eq!(ing.recovery(), None, "Runde {round}");
        for i in 0..5 {
            put(&ing, "a", events(round * 1000 + i * 100, 1 + i * 7));
            ing.flush().unwrap();
        }
        put(&ing, "a", events(round * 1000 + 900, 1));
    }
}

/// Abgelaufene Dateien verschwinden aus Stand und Ordner, jüngere bleiben, auch beim Nachbarn.
#[test]
fn expired_files_go_and_recent_ones_stay() {
    const DAY: i64 = 24 * 3600 * 1000;
    let t = TempDir::new();
    let cfg = Config {
        delete_grace: Duration::ZERO,
        ..quiet()
    };
    let ing = reopen(&t.0, cfg);
    for day in 0..5 {
        put(&ing, "a", events(day * DAY, 10));
        ing.flush().unwrap();
    }
    put(&ing, "b", events(0, 10));
    put(&ing, "b", events(4 * DAY, 10));
    ing.compact().unwrap();
    let days = |s: &Snapshot| all_times(s).iter().map(|t| t / DAY).collect::<BTreeSet<_>>();
    // Verdichtet wird nur, was in einen Tag passt: sonst liefe die alte Zeile nie ab.
    assert_eq!(ing.snapshot(&tenant("a")).files.len(), 5);
    assert_eq!(ing.expire(3 * DAY).unwrap(), 3);
    assert_eq!(days(&ing.snapshot(&tenant("a"))), BTreeSet::from([3, 4]));
    // b hat beide Tage in EINER Segmentdatei: sie bleibt, bis ihre jüngste Zeile abläuft.
    assert_eq!(days(&ing.snapshot(&tenant("b"))), BTreeSet::from([0, 4]));
    assert_eq!(ing.expire(3 * DAY).unwrap(), 0);
    ing.erase(&tenant("x")).unwrap(); // Wartet, bis das Aufräumen davor durch ist.
    assert_eq!(parquet_files(&t.0, "a").len(), 2);
    drop(ing);
    let ing = reopen(&t.0, cfg);
    assert_eq!(
        days(&ing.snapshot(&tenant("a"))),
        BTreeSet::from([3, 4]),
        "die Spanne kommt aus der Datei zurück"
    );
    assert_eq!(ing.expire(i64::MAX).unwrap(), 3);
    put(&ing, "a", events(9 * DAY, 1));
    drop(ing);
    let ing = reopen(&t.0, cfg);
    assert_eq!(days(&ing.snapshot(&tenant("a"))), BTreeSet::from([9]));
}

/// Fehlt etwas Bestätigtes, bricht das Öffnen ab, statt still weniger zu liefern.
#[test]
fn damage_to_confirmed_rows_is_an_error() {
    let t = TempDir::new();
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    put(&ing, "a", events(0, 10));
    let log = segments(&t.0).pop().unwrap();
    drop(ing);
    let mut bytes = fs::read(&log).unwrap();
    let at = durable(&t.0).2 as usize - 100;
    bytes[at] ^= 1;
    fs::write(&log, bytes).unwrap();
    assert!(
        matches!(Ingestor::open(&t.0, quiet()), Err(IngestError::Corrupt(p)) if p.ends_with(log.file_name().unwrap()))
    );
}

/// Die verdichteten Dateien (mehr als ein Segment) beider Mandanten, die der Ingestor jetzt kennt.
fn merged_files(ing: &Ingestor) -> BTreeSet<PathBuf> {
    ["a", "b"]
        .iter()
        .flat_map(|n| ing.snapshot(&tenant(n)).files.clone())
        .filter(|f| f.hi > f.lo)
        .map(|f| f.path.to_path_buf())
        .collect()
}

/// Segmentbereich aus dem Dateinamen `s<lo>-<hi>.parquet`.
fn range_of(p: &Path) -> (u64, u64) {
    let name = p.file_name().unwrap().to_str().unwrap();
    let (lo, hi) = name.strip_prefix('s').unwrap().strip_suffix(".parquet").unwrap().split_once('-').unwrap();
    (u64::from_str_radix(lo, 16).unwrap(), u64::from_str_radix(hi, 16).unwrap())
}

fn window(from: i64, to: i64) -> Filter {
    Filter {
        ts_ms: from..to,
        at_least: None,
    }
}

fn everything() -> Filter {
    window(i64::MIN, i64::MAX)
}

fn sorted(mut v: Vec<i64>) -> Vec<i64> {
    v.sort_unstable();
    v
}

/// Zone-Maps dürfen nur weglassen, was ein voller Durchlauf auch verwirft: geprüft Zeile für Zeile, frisch
/// geschrieben, aus dem Cache und nach einem Neustart.
#[test]
fn a_scan_skips_blocks_but_never_a_row() {
    let block = ROW_GROUP_ROWS as i64;
    let n = 5 * block;
    let mut all = events(0, n);
    // Die ersten zwei Blöcke ohne Wert, danach steigend, am Ende ein Wert jenseits von i64::MAX.
    for e in &mut all[2 * ROW_GROUP_ROWS..] {
        e.cost_tokens = Some(e.ts_ms as u64);
    }
    all[n as usize - 1].cost_tokens = Some(u64::MAX);
    let t = TempDir::new();
    let cfg = Config {
        max_rows: 2 * n as usize,
        ..quiet()
    };
    let a = tenant("a");
    let ing = Ingestor::open(&t.0, cfg).unwrap();
    ing.submit(&a, all.clone()).unwrap().wait().unwrap();
    ing.flush().unwrap();
    // Dazu ein Paket im Speicher, rückwärts: dort hilft kein Ausschnitt.
    let mut late = events(n, 3000);
    late.reverse();
    put(&ing, "a", late.clone());
    all.extend(late);

    let cost = |v| Filter {
        at_least: Some((Metric::CostTokens, v)),
        ..everything()
    };
    let cases = [
        (everything(), 0),
        (window(block + 5, block + 6), 4),
        (window(block - 1, block + 1), 3),
        (window(block, 2 * block), 4),
        (window(n + 100, n + 2000), 5),
        (window(-9, 0), 5),
        (cost(0), 2),
        (cost(4 * block as u64), 4),
        (cost(u64::MAX), 4),
    ];
    let check = |ing: &Ingestor, files: usize| {
        for (f, skipped) in &cases {
            let s = ing.scan(&a, f).unwrap();
            let big = |e: &UsageEvent| f.at_least.is_none_or(|(_, v)| e.cost_tokens.is_some_and(|c| c >= v));
            let fit = all.iter().filter(|e| f.ts_ms.contains(&e.ts_ms) && big(e));
            let got = s.batches.iter().flat_map(times).collect();
            assert_eq!(sorted(got), sorted(fit.map(|e| e.ts_ms).collect()), "{f:?}");
            assert_eq!(s.blocks, 4 + files, "{f:?}");
            if files == 1 {
                assert_eq!(s.skipped, *skipped, "{f:?}");
            }
        }
        let empty = Filter {
            at_least: Some((Metric::PreventedTokens, 0)),
            ..everything()
        };
        let s = ing.scan(&a, &empty).unwrap();
        assert_eq!((s.rows(), s.skipped), (0, s.blocks), "Spalte ohne Werte");
    };
    check(&ing, 1);
    check(&ing, 1);
    drop(ing);
    let ing = Ingestor::open(&t.0, cfg).unwrap();
    ing.flush().unwrap(); // Das Paket aus dem Log liegt jetzt in einer zweiten Datei.
    check(&ing, 2);
}

/// Der zweite Durchlauf entpackt nichts und liefert dieselben Puffer, auch als Ausschnitt.
#[test]
fn cached_blocks_are_shared_and_not_copied() {
    let t = TempDir::new();
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    let a = tenant("a");
    put(&ing, "a", events(0, 20_000));
    ing.flush().unwrap();
    let address = |s: &Scan| s.batches[0]["ts_ms"].as_primitive::<Int64Type>().values().as_ptr();
    let first = ing.scan(&a, &everything()).unwrap();
    assert_eq!((first.blocks, first.decoded), (2, 2));
    let again = ing.scan(&a, &everything()).unwrap();
    assert_eq!((again.decoded, address(&again)), (0, address(&first)));
    let part = ing.scan(&a, &window(100, 200)).unwrap();
    assert_eq!((part.decoded, part.rows()), (0, 100));
    assert_eq!(
        address(&part),
        address(&first).wrapping_add(100),
        "Ausschnitt wurde kopiert"
    );
    drop(ing);

    // Ohne Budget wird nichts behalten, das Ergebnis bleibt gleich.
    let none = Config {
        block_cache_bytes: 0,
        ..quiet()
    };
    let ing = Ingestor::open(&t.0, none).unwrap();
    for _ in 0..2 {
        let s = ing.scan(&a, &everything()).unwrap();
        assert_eq!((s.decoded, s.rows()), (2, 20_000));
    }
}

#[test]
fn a_scan_sees_one_tenant_and_nothing_after_erase() {
    let t = TempDir::new();
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    let (a, b) = (tenant("a"), tenant("b"));
    put(&ing, "a", events(0, 100));
    put(&ing, "b", events(1000, 100));
    ing.flush().unwrap();
    put(&ing, "a", events(100, 10));
    put(&ing, "b", events(1100, 10));
    let seen = |who: &TenantId| {
        let s = ing.scan(who, &everything()).unwrap();
        sorted(s.batches.iter().flat_map(times).collect())
    };
    for _ in 0..2 {
        assert_eq!(seen(&a), (0..110).collect::<Vec<_>>());
        assert_eq!(seen(&b), (1000..1110).collect::<Vec<_>>());
    }
    assert!(seen(&tenant("c")).is_empty());
    assert!(!t.0.join("c").exists(), "Lesen legt keinen Mandanten an");
    ing.erase(&a).unwrap();
    assert!(seen(&a).is_empty());
    assert_eq!(seen(&b).len(), 110, "Nachbar getroffen");
}

/// Jemand schiebt einem Mandanten die Datei eines anderen unter: `scan` liefert keine Zeile daraus.
#[test]
fn a_scan_refuses_the_file_of_another_tenant() {
    let t = TempDir::new();
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    put(&ing, "a", events(0, 100));
    put(&ing, "b", events(1000, 100));
    ing.flush().unwrap();
    let file = |n: &str| ing.snapshot(&tenant(n)).files[0].path.clone();
    fs::copy(file("b"), file("a")).unwrap();
    let hit = ing.scan(&tenant("a"), &everything());
    assert!(matches!(hit, Err(IngestError::Corrupt(p)) if *p == *file("a")));

    #[cfg(unix)]
    {
        fs::remove_file(file("a")).unwrap();
        std::os::unix::fs::symlink(file("b"), file("a")).unwrap();
        let hit = ing.scan(&tenant("a"), &everything());
        assert!(matches!(hit, Err(IngestError::Symlink(p)) if *p == *file("a")));
    }
}

/// Mit Fenster teilen sich mehr Pakete einen fsync, aber keines geht verloren, und niemand hängt: weder ein
/// einzelner Schreiber noch `flush` noch ein Schreiber, der nicht wiederkommt.
#[test]
fn a_commit_window_loses_nobody() {
    for (window, group) in [(0, 256), (300, 256), (300, 1), (2000, 3)] {
        let t = TempDir::new();
        let cfg = Config {
            commit_window: Duration::from_micros(window),
            commit_batches: group,
            ..churn()
        };
        let ing = Ingestor::open(&t.0, cfg).unwrap();
        std::thread::scope(|s| {
            for p in 0..6 {
                let ing = &ing;
                // Jeder hört nach einer anderen Zahl Pakete auf.
                s.spawn(move || (0..10 + p * 5).for_each(|b| _ = put(ing, "a", events((p * 100 + b) * 10, 10))));
            }
        });
        ing.flush().unwrap();
        let want: Vec<i64> = (0..6)
            .flat_map(|p| (0..10 + p * 5).flat_map(move |b| (0..10).map(move |i| (p * 100 + b) * 10 + i)))
            .collect();
        assert_eq!(
            all_times(&ing.snapshot(&tenant("a"))),
            want,
            "Fenster {window} µs, Gruppe {group}"
        );
    }
}

/// Kein eigener Test, sondern der Kindprozess für `kill_9_loses_and_doubles_nothing`.
///
/// Das Kind schreibt ohne Ende. Sobald es im eigenen Stand eine Datei sieht, die es selbst durch Verdichten
/// erzeugt hat, druckt es `VERDICHTET.`. Das ist das Zeichen für den Elternprozess; kein Schlaf, keine Zeitschätzung.
#[test]
#[ignore = "Kindprozess"]
fn crash_child() {
    let Some(root) = std::env::var_os("OCDB_CRASH_ROOT") else {
        return;
    };
    let from: i64 = std::env::var("OCDB_CRASH_FROM").unwrap().parse().unwrap();
    // So lange bleiben ersetzte Dateien liegen. Bei 0 verschwinden sie sofort nach dem Verdichten.
    let grace: u64 = std::env::var("OCDB_CRASH_GRACE").unwrap().parse().unwrap();
    let ing = Ingestor::open(
        Path::new(&root),
        Config {
            delete_grace: Duration::from_secs(grace),
            // Die vier Schreiber zählen in Schritten von 100 000 Paketen auseinander, ihre erfundenen Zeitstempel
            // liegen bis zu 42 Stunden weit auseinander. Mit der Standardgrenze von 24 Stunden legte der Planer
            // eine Datei nur dann zusammen, wenn die Schreiber zufällig ungleich schnell liefen: der Test schlug
            // je nach Scheduler fehl. Die Aufbewahrung ist hier nicht der Gegenstand.
            max_file_span: Duration::from_secs(1 << 40),
            // Jeder zweite Lauf mit Fenster: der Absturz trifft dann auch wartende Gruppen.
            commit_window: Duration::from_micros(if from / 1_000_000 % 2 == 1 { 300 } else { 0 }),
            ..churn()
        },
    )
    .unwrap();
    // Was schon beim Öffnen verdichtet dalag, stammt aus einer früheren Runde und zählt nicht.
    let before = merged_files(&ing);
    std::thread::scope(|s| {
        let (ing, before) = (&ing, &before);
        s.spawn(move || {
            while merged_files(ing).is_subset(before) {
                std::thread::sleep(Duration::from_millis(1));
            }
            println!("VERDICHTET.");
        });
        for p in 0..4 {
            s.spawn(move || {
                for b in 0.. {
                    let nr = from + p * 100_000 + b;
                    put(ing, ["a", "b"][nr as usize % 2], events(nr * 500, 500));
                    println!("ACK {nr}.");
                }
            });
        }
    });
}

/// SIGKILL mitten im Schreiben, Umschichten und Verdichten, fünfmal auf denselben Daten: jede sichtbare
/// Datei ist ganz, jedes bestätigte Paket ist genau einmal da, unbestätigte ganz oder gar nicht.
/// Belegt den Absturz des Prozesses, nicht den Stromausfall.
///
/// Getötet wird erst, wenn das Kind gemeldet hat, dass es verdichtet hat (und genug Pakete bestätigt sind). Früher
/// hing das an einer Paketzahl: auf einem schnellen Rechner waren die Pakete durch, bevor der Hintergrund auch nur
/// einmal verdichtet hatte, und der Test schlug ohne Fehler im Code fehl.
///
/// In den Runden 1 und 3 bleiben ersetzte Dateien eine Stunde liegen. Dann liegen nach dem Verdichten die neue
/// Datei und ihre Quellen nebeneinander auf der Platte, bis das Kind stirbt: genau der Zustand, in dem ein
/// falscher Wiederanlauf Zeilen doppelt zählen würde. Er wird in diesen Runden nicht dem Zufall überlassen,
/// sondern vor dem Wiederöffnen auf der Platte nachgewiesen.
#[test]
fn kill_9_loses_and_doubles_nothing() {
    let t = TempDir::new();
    let mut acked = BTreeSet::new();
    for round in 0..5 {
        let long_grace = round % 2 == 1;
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["crash_child", "--exact", "--ignored", "--nocapture"])
            .env("OCDB_CRASH_ROOT", &t.0)
            .env("OCDB_CRASH_FROM", (round * 1_000_000).to_string())
            .env("OCDB_CRASH_GRACE", if long_grace { "3600" } else { "0" })
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let out = child.stdout.take().unwrap();
        let (tx, lines) = mpsc::channel();
        let reader = std::thread::spawn(move || {
            for line in BufReader::new(out).lines().map_while(std::result::Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let (mut n, mut merged, mut killed) = (0, false, false);
        let patience = Instant::now() + Duration::from_secs(120);
        loop {
            let line = if killed {
                lines.recv().ok() // Bis das Ende der Leitung kommt.
            } else {
                match lines.recv_timeout(patience.saturating_duration_since(Instant::now())) {
                    Ok(line) => Some(line),
                    Err(mpsc::RecvTimeoutError::Disconnected) => None,
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        child.kill().unwrap();
                        child.wait().unwrap();
                        panic!("Runde {round}: nach 120 s noch nicht verdichtet ({n} Pakete bestätigt)");
                    }
                }
            };
            let Some(line) = line else { break };
            // Die letzte Zeile kann abgeschnitten sein; dann fehlt der Punkt.
            if let Some(nr) = line.split_once("ACK ").and_then(|(_, r)| r.strip_suffix('.')) {
                acked.insert(nr.parse::<i64>().unwrap());
                n += 1;
            } else if line == "VERDICHTET." {
                merged = true;
            }
            if !killed && merged && n >= 60 + round * 37 {
                child.kill().unwrap();
                killed = true;
            }
        }
        child.wait().unwrap();
        reader.join().unwrap();
        assert!(killed, "Runde {round}: das Kind endete von selbst");
        let mut inside = 0;
        for name in ["a", "b"] {
            let files = parquet_files(&t.0, name);
            for f in &files {
                let rows: usize = read(f).iter().map(RecordBatch::num_rows).sum();
                assert_eq!(rows % 500, 0, "halbe Datei");
            }
            // Eine Datei, in deren Bereich eine andere liegt: Verdichtetes und seine Quelle zugleich.
            let ranges: Vec<_> = files.iter().map(|f| range_of(f)).collect();
            inside += ranges
                .iter()
                .filter(|(lo, hi)| ranges.iter().any(|r| r != &(*lo, *hi) && lo <= &r.0 && &r.1 <= hi))
                .count();
        }
        if long_grace {
            assert!(inside > 0, "Runde {round}: Verdichtetes und seine Quellen lagen nicht nebeneinander");
        }
        let ing = reopen(&t.0, quiet());
        let mut found: BTreeMap<i64, usize> = BTreeMap::new();
        let mut compacted = 0;
        for (i, name) in ["a", "b"].iter().enumerate() {
            let s = ing.snapshot(&tenant(name));
            compacted += s.files.iter().filter(|f| f.hi > f.lo).count();
            for ts in all_times(&s) {
                assert_eq!(ts / 500 % 2, i as i64, "Zeile beim falschen Mandanten");
                *found.entry(ts / 500).or_default() += 1;
            }
        }
        assert!(compacted > 0, "Runde {round}: die verdichtete Datei fehlt nach dem Wiederanlauf");
        assert!(found.values().all(|n| *n == 500), "Paket halb oder doppelt");
        assert!(acked.iter().all(|nr| found.contains_key(nr)), "bestätigtes Paket fehlt");
    }
}
