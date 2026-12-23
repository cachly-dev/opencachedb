//! Verhalten von außen: Einzelzugriff, Änderungen, Verdichten, Mandanten.

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};

use common::*;
use opencachedb_hot::*;

#[test]
fn put_get_replace_delete_survive_a_restart() {
    let d = TempDir::new();
    let a = t("a");
    let s = d.open();
    assert_eq!(s.get(&a, "k1"), None);
    s.put_batch(&a, &records(0..100, 1)).unwrap();
    s.put(&a, "k1", &event(2)).unwrap();
    s.put(&a, "neu", &event(3)).unwrap();
    assert!(s.delete(&a, "k2").unwrap());
    assert!(!s.delete(&a, "k2").unwrap());
    assert!(!s.delete(&a, "nie da").unwrap());
    let check = |s: &HotStore| {
        assert_eq!(
            s.get_many(&a, &["k0", "k1", "k2", "neu", "nie da"]),
            [Some(event(1)), Some(event(2)), None, Some(event(3)), None]
        );
    };
    check(&s);
    drop(s);
    let s = d.open(); // aus dem WAL
    check(&s);
    drop(s);
    let s = d.open(); // aus Parquet
    check(&s);
    s.compact(&a).unwrap();
    check(&s);
    // Wieder anlegen nach dem Löschen, über alle Wege.
    s.put(&a, "k2", &event(9)).unwrap();
    drop(s);
    assert_eq!(d.open().get(&a, "k2"), Some(event(9)));
}

#[test]
fn analytics_see_the_last_version_and_no_tombstones() {
    let d = TempDir::new();
    let a = t("a");
    let s = d.open();
    s.put_batch(&a, &records(0..10, 1)).unwrap();
    s.put(&a, "k1", &event(2)).unwrap();
    s.put(&a, "k1", &event(3)).unwrap();
    s.delete(&a, "k2").unwrap();
    s.flush().unwrap();
    let mut want: BTreeMap<_, _> = (0..10).map(|k| (format!("k{k}"), 1)).collect();
    want.insert("k1".into(), 3);
    want.remove("k2");
    assert_eq!(analytics(&d.0, "a"), want);
    s.compact(&a).unwrap();
    assert_eq!(files(&d.0, "a").len(), 1);
    assert_eq!(analytics(&d.0, "a"), want);
    assert_eq!(s.stats().entries, 9, "Tombstones sind nach dem Verdichten weg");
    // Nichts Neues: dieselbe Datei bleibt.
    let before = files(&d.0, "a");
    s.compact(&a).unwrap();
    assert_eq!(files(&d.0, "a"), before);
    // Ein Paket mit doppeltem Schlüssel: der letzte gilt.
    let mut twice = records([5, 5].into_iter(), 7);
    twice[1].event = event(8);
    s.put_batch(&a, &twice).unwrap();
    want.insert("k5".into(), 8);
    assert_eq!((s.get(&a, "k5"), analytics(&d.0, "a")), (Some(event(8)), want));
    // Alles löschen.
    for k in 0..10 {
        s.delete(&a, &format!("k{k}")).unwrap();
    }
    s.compact(&a).unwrap();
    assert!(analytics(&d.0, "a").is_empty());
    assert_eq!((s.stats().entries, s.stats().index_bytes), (0, 0));
    drop(s);
    assert_eq!(d.open().get(&a, "k5"), None);
}

#[test]
fn leftovers_of_an_interrupted_compaction_revive_nothing() {
    let d = TempDir::new();
    let a = t("a");
    let s = d.open();
    s.put_batch(&a, &records(0..5, 1)).unwrap();
    let old = files(&d.0, "a").remove(0);
    let copy = fs::read(&old).unwrap();
    s.delete(&a, "k0").unwrap();
    s.compact(&a).unwrap();
    drop(s);
    // Absturz nach dem Umbenennen, vor dem Löschen; dazu ein halber Schreiber.
    fs::write(&old, copy).unwrap();
    fs::write(old.with_extension("parquet.tmp"), b"halb").unwrap();
    assert!(!analytics(&d.0, "a").contains_key("k0"));
    let s = d.open();
    assert_eq!((s.get(&a, "k0"), s.get(&a, "k1")), (None, Some(event(1))));
    assert_eq!(fs::read_dir(d.0.join("a/records")).unwrap().count(), 1);
}

#[test]
fn tenants_never_touch_each_other() {
    let d = TempDir::new();
    let (a, b) = (t("a"), t("b"));
    let s = d.open();
    s.put_batch(&a, &records(0..50, 1)).unwrap();
    s.put_batch(&b, &records(0..50, 2)).unwrap();
    s.put(&b, "nur b", &event(2)).unwrap();
    // Gleiche Schlüssel, und Schlüssel, die den fremden Mandanten nennen.
    for key in [
        "nur b",
        "b/nur b",
        "../b/nur b",
        "b:nur b",
        "b\0nur b",
        "' OR 1=1 --",
        "*",
        "%",
    ] {
        assert_eq!(s.get(&a, key), None, "{key:?}");
        assert!(!s.delete(&a, key).unwrap(), "{key:?}");
    }
    for k in 0..50 {
        s.delete(&a, &format!("k{k}")).unwrap();
        s.put(&a, "nur b", &event(1)).unwrap();
    }
    s.compact(&a).unwrap();
    let check = |s: &HotStore| {
        assert!((0..50).all(|k| s.get(&b, &format!("k{k}")) == Some(event(2))));
        assert_eq!(s.get(&b, "nur b"), Some(event(2)));
        assert_eq!((s.get(&a, "k0"), s.get(&a, "nur b")), (None, Some(event(1))));
        assert_eq!(s.get(&t("A"), "k0"), None);
    };
    check(&s);
    drop(s);
    check(&d.open());
    assert_eq!((analytics(&d.0, "a").len(), analytics(&d.0, "b").len()), (1, 51));
}

#[test]
fn misplaced_files_and_links_are_refused() {
    let d = TempDir::new();
    let s = d.open();
    s.put_batch(&t("b"), &records(0..5, 1)).unwrap();
    drop(s);
    let dir = d.0.join("a").join(TABLE_DIR);
    fs::create_dir_all(&dir).unwrap();
    let foreign = files(&d.0, "b").remove(0);
    let here = dir.join(foreign.file_name().unwrap());
    fs::copy(&foreign, &here).unwrap();
    let open = || HotStore::open(&d.0, Config::default());
    assert!(matches!(open(), Err(HotError::ForeignRow(_))));
    fs::remove_file(&here).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        symlink(&foreign, &here).unwrap();
        assert!(matches!(open(), Err(HotError::Symlink(_))));
        fs::remove_file(&here).unwrap();
        fs::remove_dir(&dir).unwrap();
        symlink(d.0.join("b").join(TABLE_DIR), &dir).unwrap();
        assert!(matches!(open(), Err(HotError::Symlink(_))));
        fs::remove_file(&dir).unwrap();
        // Auch wenn der Link erst nach dem Öffnen entsteht.
        let s = open().unwrap();
        symlink(d.0.join("b").join(TABLE_DIR), &dir).unwrap();
        assert!(matches!(
            s.put_batch(&t("a"), &records(0..1, 9)),
            Err(HotError::Symlink(_))
        ));
        assert_eq!(files(&d.0, "b").len(), 1);
    }
}

#[test]
fn limits_are_enforced() {
    let d = TempDir::new();
    let a = t("a");
    let cfg = Config {
        max_index_bytes: 2_000,
        max_rows: 50,
        ..Config::default()
    };
    let s = HotStore::open(&d.0, cfg).unwrap();
    assert!(matches!(HotStore::open(&d.0, cfg), Err(HotError::Locked)));
    for bad in ["", &"x".repeat(MAX_KEY_BYTES + 1)] {
        assert!(matches!(s.put(&a, bad, &event(1)), Err(HotError::InvalidKey)));
        assert!(matches!(s.delete(&a, bad), Err(HotError::InvalidKey)));
        assert_eq!(s.get(&a, bad), None);
    }
    let long = UsageEvent {
        query_hash: Some("x".repeat(MAX_HASH_BYTES + 1)),
        ..event(1)
    };
    assert!(matches!(s.put(&a, "k", &long), Err(HotError::TooLarge)));
    assert!(matches!(s.put_batch(&a, &[]), Err(HotError::EmptyBatch)));
    assert!(matches!(s.put_batch(&a, &records(0..51, 1)), Err(HotError::TooLarge)));
    // Das Budget weist ab, bevor etwas geschrieben ist.
    assert!(matches!(s.put_batch(&a, &records(0..50, 1)), Err(HotError::IndexFull)));
    assert!(files(&d.0, "a").is_empty());
    assert_eq!(s.stats().index_bytes, 0);
    let n = (0..)
        .take_while(|n| s.put(&a, &format!("k{n}"), &event(1)).is_ok())
        .count();
    // Eine Zeile kostet rund 43 Byte (Kopf, Platz, Schlüssel, Wert); der Mandant zählt nicht mehr mit.
    assert!((40..52).contains(&n), "{n}");
    // Voll heißt nicht blockiert: Löschen macht Platz.
    assert!(s.delete(&a, "k0").unwrap());
    s.compact(&a).unwrap();
    s.put(&a, "wieder", &event(1)).unwrap();
}

#[test]
fn a_torn_tail_is_ignored_and_damage_in_the_middle_is_reported() {
    let d = TempDir::new();
    let a = t("a");
    let one = Config {
        wal_lanes: 1, // Alle drei Rahmen in einer Datei.
        ..Config::default()
    };
    let s = HotStore::open(&d.0, one).unwrap();
    let mut ends = Vec::new();
    for i in 0..3 {
        s.put(&a, &format!("k{i}"), &event(i)).unwrap();
        ends.push(s.stats().wal_bytes as usize);
    }
    drop(s);
    let wal = d.wal().remove(0);
    let whole = fs::read(&wal).unwrap();
    // Kipper im mittleren Rahmen: dahinter steht noch ein bestätigter.
    let mut bad = whole.clone();
    bad[ends[0] + 20] ^= 1;
    fs::write(&wal, &bad).unwrap();
    assert!(matches!(
        HotStore::open(&d.0, Config::default()),
        Err(HotError::Corrupt(_))
    ));
    // Abgerissener letzter Rahmen, und einer mit vertauschten Seiten.
    let torn = whole[..ends[2] - 3].to_vec();
    let mut zeros = whole.clone();
    zeros[ends[1]..ends[1] + 12].fill(0);
    for tail in [torn, zeros] {
        let d = TempDir::new();
        fs::create_dir_all(d.0.join(WAL_DIR)).unwrap();
        fs::write(d.0.join(".records-wal/00000000000000000000.wal"), tail).unwrap();
        let s = d.open();
        assert_eq!(
            s.get_many(&a, &["k0", "k1", "k2"]),
            [Some(event(0)), Some(event(1)), None]
        );
        s.put(&a, "k2", &event(7)).unwrap();
        drop(s);
        assert_eq!(d.open().get(&a, "k2"), Some(event(7)));
    }
}

/// Ein Absturz kann auf jeder Spur ein Ende abreißen. Verloren geht je Spur höchstens dieser letzte Rahmen; ein Schaden
/// davor hält auf jeder Spur an.
#[test]
fn every_lane_may_have_a_torn_tail_but_no_damage_before_it() {
    let (a, key) = (t("a"), |i: i64| format!("k{i}"));
    for lane in 0..4usize {
        let d = TempDir::new();
        let s = d.open();
        // Ein Schreiber füllt reihum: Spur `i % 4` bekommt `ki`.
        (0..12).for_each(|i| s.put(&a, &key(i), &event(i)).unwrap());
        drop(s);
        let logs = d.wal();
        assert_eq!(logs.len(), 4);
        let whole: Vec<_> = logs.iter().map(|p| fs::read(p).unwrap()).collect();
        let mut bad = whole[lane].clone();
        bad[20] ^= 1;
        fs::write(&logs[lane], &bad).unwrap();
        assert!(matches!(
            HotStore::open(&d.0, Config::default()),
            Err(HotError::Corrupt(p)) if p.file_name() == logs[lane].file_name()
        ));
        for (p, b) in logs.iter().zip(&whole).take(lane + 1) {
            let end = b.iter().rposition(|x| *x != 0).unwrap();
            fs::write(p, &b[..end]).unwrap();
        }
        for _ in 0..2 {
            let s = d.open();
            for i in 0..12 {
                let torn = i >= 8 && i as usize % 4 <= lane;
                assert_eq!(s.get(&a, &key(i)), (!torn).then(|| event(i)), "Spur {lane}, k{i}");
            }
        }
    }
}

/// Ein Ziel darf mit anderer Spurenzahl wieder geöffnet werden, auch mit Unsinn darin.
#[test]
fn the_number_of_lanes_may_change() {
    let (d, a) = (TempDir::new(), t("a"));
    for (n, lanes) in [4, 1, 0, 3, usize::MAX].into_iter().enumerate() {
        let cfg = Config {
            wal_lanes: lanes,
            ..Config::default()
        };
        let s = HotStore::open(&d.0, cfg).unwrap();
        assert_eq!(d.wal().len(), lanes.clamp(1, MAX_WAL_LANES));
        s.put(&a, &format!("k{n}"), &event(n as i64)).unwrap();
        if n % 2 == 0 {
            s.flush().unwrap();
        }
        assert!((0..=n).all(|i| s.get(&a, &format!("k{i}")) == Some(event(i as i64))));
    }
}

/// Leser, Einzelschreiber, Pakete und Verdichten gleichzeitig. Jeder Schlüssel hat einen Schreiber;
/// Leser dürfen nie eine ältere Fassung nach einer neueren sehen, auch nicht in den Dateien.
#[test]
fn readers_never_go_back_in_time() {
    let d = TempDir::new();
    let cfg = Config {
        max_wal_bytes: 8 << 10, // Das WAL wird dauernd umgeschrieben.
        ..Config::default()
    };
    let s = HotStore::open(&d.0, cfg).unwrap();
    let names = ["a", "b"];
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        for name in names {
            let (s, stop) = (&s, &stop);
            scope.spawn(move || {
                let (tenant, mut last) = (t(name), [0; 8]);
                while !stop.load(Ordering::Relaxed) {
                    for (k, seen) in last.iter_mut().enumerate() {
                        if let Some(e) = s.get(&tenant, &format!("k{k}")) {
                            assert!(e.ts_ms >= *seen, "{} nach {seen}", e.ts_ms);
                            *seen = e.ts_ms;
                        }
                    }
                }
            });
            scope.spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    s.compact(&t(name)).unwrap();
                }
            });
        }
        let writers: Vec<_> = (0..8i64)
            .map(|k| {
                let s = &s;
                scope.spawn(move || {
                    let tenant = t(names[k as usize % 2]);
                    for n in 1..=400 {
                        if n % 10 == 0 {
                            s.put_batch(&tenant, &records([k].into_iter(), n)).unwrap();
                        } else if n % 7 == 0 {
                            assert!(s.delete(&tenant, &format!("k{k}")).unwrap());
                            assert_eq!(s.get(&tenant, &format!("k{k}")), None);
                            continue;
                        } else {
                            s.put(&tenant, &format!("k{k}"), &event(n)).unwrap();
                        }
                        assert_eq!(s.get(&tenant, &format!("k{k}")), Some(event(n)), "eigene Änderung");
                    }
                })
            })
            .collect();
        let ok = writers.into_iter().map(|w| w.join()).all(|r| r.is_ok());
        stop.store(true, Ordering::Relaxed);
        assert!(ok);
    });
    s.flush().unwrap();
    for (i, name) in names.iter().enumerate() {
        let want: BTreeMap<_, _> = (0..8).filter(|k| k % 2 == i).map(|k| (format!("k{k}"), 400)).collect();
        assert_eq!(analytics(&d.0, name), want);
    }
}

#[test]
fn small_packages_go_through_the_log_and_end_up_in_one_file() {
    let d = TempDir::new();
    let (a, b) = (t("a"), t("b"));
    let s = HotStore::open(&d.0, Config::default()).unwrap();
    for n in 0..10 {
        s.put_batch(&a, &records(n * 1000..(n + 1) * 1000, n)).unwrap();
    }
    s.put_batch(&b, &records(0..1001, 1)).unwrap();
    assert_eq!((files(&d.0, "a").len(), files(&d.0, "b").len()), (0, 1));
    drop(s);
    let s = HotStore::open(&d.0, Config::default()).unwrap();
    assert_eq!(files(&d.0, "a").len(), 1);
    assert_eq!(analytics(&d.0, "a").len(), 10_000);
    assert_eq!(s.get(&a, "k9999"), Some(event(9)));
}

/// Kleine Pakete hinterlassen auch nebeneinander keine winzigen Dateien, größere werden dann je eine.
#[test]
fn small_packages_share_the_wal() {
    let d = TempDir::new();
    let s = HotStore::open(&d.0, Config::default()).unwrap();
    let small = Config::default().always_wal_rows as i64;
    std::thread::scope(|scope| {
        for w in 0..8 {
            let s = &s;
            scope.spawn(move || {
                for n in 0..20 {
                    let rows: Vec<_> = (0..small)
                        .map(|i| Record {
                            id: format!("{w}-{n}-{i}"),
                            event: event(i),
                        })
                        .collect();
                    s.put_batch(&t("a"), &rows).unwrap();
                }
            });
        }
    });
    assert_eq!(files(&d.0, "a").len(), 0);
    s.flush().unwrap();
    assert_eq!(analytics(&d.0, "a").len(), 8 * 20 * small as usize);
}

/// Ein Mandant, dessen Ordner nach dem ersten Schreiben zum Link auf den Nachbarn wird, schreibt und löscht dort nichts.
#[cfg(unix)]
#[test]
fn a_link_planted_later_reaches_nobody() {
    use std::os::unix::fs::symlink;
    let d = TempDir::new();
    let s = d.open();
    for name in ["a", "b"] {
        s.put_batch(&t(name), &records(0..5, 1)).unwrap();
    }
    let before = files(&d.0, "b");
    fs::rename(d.0.join("a"), d.0.join("a.old")).unwrap();
    symlink(d.0.join("b"), d.0.join("a")).unwrap();
    assert!(matches!(
        s.put_batch(&t("a"), &records(0..5, 2)),
        Err(HotError::Symlink(_))
    ));
    assert!(matches!(s.put(&t("a"), "k0", &event(3)), Err(HotError::Symlink(_))));
    assert!(matches!(s.compact(&t("a")), Err(HotError::Symlink(_))));
    assert_eq!(files(&d.0, "b"), before);
    drop(s);
    fs::remove_file(d.0.join("a")).unwrap();
    fs::rename(d.0.join("a.old"), d.0.join("a")).unwrap();
    drop(d.open());
    assert_eq!(analytics(&d.0, "a").len(), 5);
    assert_eq!(analytics(&d.0, "b").len(), 5);
}

/// Links und Sonderdateien im Log und an der Sperre sind Fehler. Eine Pipe ließe das Öffnen sonst für immer warten;
/// hier steht ein Socket für sie, der braucht kein `mkfifo`.
#[cfg(unix)]
#[test]
fn links_and_special_files_beside_the_tables_are_refused() {
    use std::os::unix::{fs::symlink, net::UnixListener};
    for name in [".lock", WAL_DIR, ".records-wal/00000000000000000000.wal"] {
        let d = TempDir::new();
        let (target, p) = (d.0.join("elsewhere"), d.0.join(name));
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        if name == WAL_DIR {
            fs::create_dir(&target).unwrap();
        } else {
            fs::write(&target, b"").unwrap();
            let socket = UnixListener::bind(&p).unwrap();
            assert!(matches!(
                HotStore::open(&d.0, Config::default()),
                Err(HotError::Symlink(_))
            ));
            drop(socket);
            fs::remove_file(&p).unwrap();
        }
        symlink(&target, &p).unwrap();
        assert!(matches!(
            HotStore::open(&d.0, Config::default()),
            Err(HotError::Symlink(_))
        ));
    }
}

/// `opencachedb-ingest` benutzt dasselbe Ziel, mit eigenem WAL und eigener Tabelle. Keiner darf den anderen stören.
#[test]
fn the_append_path_shares_the_folder() {
    use opencachedb_ingest::{Config as IngestConfig, Ingestor};
    let d = TempDir::new();
    let a = t("a");
    for round in 0..3 {
        let ing = Ingestor::open(&d.0, IngestConfig::default()).unwrap();
        let s = d.open();
        ing.submit(&a, vec![event(round)]).unwrap().wait().unwrap();
        s.put(&a, &format!("k{round}"), &event(round)).unwrap();
        if round == 1 {
            ing.erase(&a).unwrap();
            s.compact(&a).unwrap();
        }
        ing.flush().unwrap();
        s.flush().unwrap();
        for i in 0..=round {
            assert_eq!(s.get(&a, &format!("k{i}")), Some(event(i)));
        }
        let rows: usize = ing.snapshot(&a).files.iter().map(|f| f.rows).sum();
        assert_eq!(rows, [1, 0, 1][round as usize]);
    }
}
