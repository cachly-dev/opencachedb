//! Angriffe aus dem Audit vom Dezember 2026 (`docs/internal/opencachedb-security-audit-2026-12.md`).
//! Jeder Test ist vor der Behebung gescheitert.
#![cfg(unix)]

use std::collections::HashMap;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use arrow_schema::Schema;
use opencachedb_ingest::*;

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> TempDir {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ocdb-redteam-{}-{n}", std::process::id()));
        fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn tenant(name: &str) -> TenantId {
    TenantId::new(name).unwrap()
}

fn events(n: i64) -> Vec<UsageEvent> {
    let event = |ts_ms| UsageEvent {
        ts_ms,
        event: EventKind::Query,
        query_hash: Some("x".repeat(32)),
        hit: None,
        latency_us: None,
        cost_tokens: None,
        lesson_row_id: None,
        injected_tokens: None,
        prevented_tokens: None,
        prevented_error: None,
    };
    (0..n).map(event).collect()
}

fn quiet() -> Config {
    Config {
        flush_interval: Duration::from_secs(3600),
        ..Config::default()
    }
}

fn put(ing: &Ingestor, name: &str, n: i64) {
    ing.submit(&tenant(name), events(n)).unwrap().wait().unwrap();
}

/// Spalten eines Pakets, wie sie ein Aufrufer von `submit_columns` baut.
fn columns(ing: &Ingestor, n: i64) -> RecordBatch {
    put(ing, "vorlage", n);
    let s = ing.snapshot(&tenant("vorlage"));
    s.hot[s.hot.len() - 1].rows.clone()
}

fn with_event(rows: &RecordBatch, event: &str) -> RecordBatch {
    let mut c: Vec<ArrayRef> = rows.columns().to_vec();
    c[1] = Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
        event,
        rows.num_rows(),
    )));
    RecordBatch::try_new(schema(), c).unwrap()
}

/// Scheitert, statt den Testlauf aufzuhalten.
fn within<T: Send + 'static>(what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || tx.send(f()));
    rx.recv_timeout(Duration::from_secs(20))
        .unwrap_or_else(|_| panic!("{what}: hängt oder ist abgestürzt"))
}

/// `query_hash` war begrenzt, `event` nicht: 100.000 Zeichen je Zeile kamen durch, und ab 2 GiB je Segment
/// wäre das Schreiben der Parquet-Dateien für alle Mandanten stehen geblieben.
#[test]
fn the_event_column_takes_only_known_events() {
    let t = TempDir::new();
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    let rows = columns(&ing, 2);
    for bad in ["", "Query", "query ", "query\0", &"x".repeat(100_000)] {
        let r = ing.submit_columns(&tenant("a"), with_event(&rows, bad));
        assert!(matches!(r, Err(IngestError::Schema)), "{} Zeichen", bad.len());
    }
    for good in ["query", "recall", "credit"] {
        let r = ing.submit_columns(&tenant("a"), with_event(&rows, good));
        r.unwrap().wait().unwrap();
    }
}

/// Ein kleiner Ausschnitt hielt den ganzen Puffer fest, aus dem er stammt.
#[test]
fn a_small_slice_does_not_keep_a_large_buffer_alive() {
    let t = TempDir::new();
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    let rows = columns(&ing, 60_000);
    let part = rows.slice(30_000, 10);
    ing.submit_columns(&tenant("a"), part.clone()).unwrap().wait().unwrap();
    let kept = ing.snapshot(&tenant("a")).hot[0].rows.clone();
    assert_eq!(kept, part);
    let bytes = kept.get_array_memory_size();
    assert!(bytes < 64 << 10, "{bytes} Bytes für 10 Zeilen");
}

/// Beiwerk am Schema darf weder Plätze im Puffer kosten noch ins WAL gelangen.
#[test]
fn schema_metadata_costs_no_queue_slot() {
    let t = TempDir::new();
    let cfg = Config {
        queue_batches: 1,
        ..quiet()
    };
    let ing = Arc::new(Ingestor::open(&t.0, cfg).unwrap());
    let rows = columns(&ing, 1);
    let meta = HashMap::from([("k".to_owned(), "GEHEIM".repeat(1000))]);
    let odd = Schema::new_with_metadata(schema().fields().clone(), meta);
    let odd = RecordBatch::try_new(Arc::new(odd), rows.columns().to_vec()).unwrap();
    within("submit nach Paketen mit Metadaten", move || {
        for _ in 0..3 {
            ing.submit_columns(&tenant("a"), odd.clone()).unwrap().wait().unwrap();
        }
        put(&ing, "a", 1);
        assert_eq!(ing.snapshot(&tenant("a")).rows(), 4);
    });
}

/// Werte, bei denen Textspalten über 2 GiB wachsen könnten: dann ließe sich ein Segment nie schreiben.
#[test]
fn settings_that_could_overflow_a_column_are_refused() {
    let t = TempDir::new();
    let too_much = i32::MAX as usize / MAX_HASH_BYTES + 1;
    for cfg in [
        Config {
            max_file_rows: too_much,
            ..quiet()
        },
        Config {
            max_rows: too_much,
            queue_batches: 1,
            ..quiet()
        },
        Config {
            max_rows: usize::MAX,
            ..quiet()
        },
        Config {
            queue_batches: 256,
            max_rows: 1 << 20,
            ..quiet()
        },
        Config {
            segment_bytes: 1 << 31,
            ..quiet()
        },
    ] {
        assert!(
            matches!(Ingestor::open(&t.0, cfg), Err(IngestError::InvalidConfig)),
            "{cfg:?}"
        );
    }
}

#[test]
fn the_number_of_tenants_is_limited_but_known_ones_go_on() {
    let t = TempDir::new();
    let cfg = Config {
        max_tenants: 3,
        ..quiet()
    };
    let ing = Ingestor::open(&t.0, cfg).unwrap();
    // Löschen unbekannter Mandanten legt nichts an.
    for i in 0..10 {
        ing.erase(&tenant(&format!("nie-da-{i}"))).unwrap();
    }
    (0..3).for_each(|i| put(&ing, &format!("t{i}"), 1));
    for r in [
        ing.submit(&tenant("t3"), events(1)).err(),
        ing.try_submit(&tenant("t4"), events(1)).err().map(|r| r.error),
        ing.submit_columns(&tenant("t5"), ing.snapshot(&tenant("t0")).hot[0].rows.clone())
            .err(),
    ] {
        assert!(matches!(r, Some(IngestError::TooManyTenants)), "{r:?}");
    }
    put(&ing, "t0", 1);
    ing.erase(&tenant("t1")).unwrap();
    assert_eq!(ing.snapshot(&tenant("t0")).rows(), 2);
    // Was schon da ist, wird immer geöffnet.
    ing.flush().unwrap();
    drop(ing);
    let ing = Ingestor::open(&t.0, Config { max_tenants: 1, ..cfg }).unwrap();
    assert_eq!(ing.snapshot(&tenant("t0")).rows(), 2);
    assert_eq!(ing.snapshot(&tenant("t2")).rows(), 1);
}

fn files(ing: &Ingestor, name: &str) -> Vec<(PathBuf, Vec<u8>)> {
    let read = |f: &DataFile| (f.path.to_path_buf(), fs::read(&f.path).unwrap());
    ing.snapshot(&tenant(name)).files.iter().map(read).collect()
}

/// Nach dem ersten Paket wurde das Verzeichnis nicht mehr geprüft. Zeigte es inzwischen auf den Nachbarn,
/// löschte `erase` dessen Dateien.
#[test]
fn erase_does_not_follow_a_link_to_the_neighbour() {
    for link in ["a", "a/usage_events"] {
        let t = TempDir::new();
        let ing = Arc::new(Ingestor::open(&t.0, quiet()).unwrap());
        put(&ing, "a", 1);
        put(&ing, "b", 1);
        put(&ing, "c", 1);
        ing.flush().unwrap();
        let theirs = files(&ing, "b");
        fs::rename(t.0.join(link), t.0.join(".weg")).unwrap();
        symlink(t.0.join(link.replacen('a', "b", 1)), t.0.join(link)).unwrap();
        let (ing, theirs) = within("erase", move || {
            assert!(matches!(erase(&ing, "a"), Err(IngestError::Symlink(_))), "{link}");
            (ing, theirs)
        });
        assert!(
            theirs.iter().all(|(p, bytes)| fs::read(p).is_ok_and(|b| b == *bytes)),
            "{link}"
        );
        // Die anderen arbeiten weiter.
        within("erase des Nachbarn", move || erase(&ing, "c")).unwrap();
    }
}

fn erase(ing: &Ingestor, name: &str) -> Result<()> {
    ing.erase(&tenant(name))
}

/// Ein ausgelegter Link unter einem vorhersagbaren Namen ließ den Schreiber eine fremde Datei leeren.
#[test]
fn planted_links_do_not_redirect_writes() {
    let victim = |t: &TempDir| {
        let v = t.0.join(".opfer");
        fs::write(&v, b"wichtig").unwrap();
        v
    };
    let whole = |v: &Path| assert_eq!(fs::read(v).unwrap(), b"wichtig");

    // Hilfsdateien: der Link verschwindet, das Ziel bleibt.
    let t = TempDir::new();
    let v = victim(&t);
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    put(&ing, "a", 1);
    let dir = t.0.join("a").join(TABLE_DIR);
    fs::create_dir_all(&dir).unwrap();
    let segment = ing.submit(&tenant("a"), events(1)).unwrap().wait().unwrap().segment;
    symlink(&v, dir.join(format!("s{segment:016x}-{segment:016x}.parquet.tmp"))).unwrap();
    symlink(&v, t.0.join(WAL_DIR).join("next.spare")).unwrap();
    ing.flush().unwrap();
    whole(&v);
    assert_eq!(ing.snapshot(&tenant("a")).files[0].rows, 2);
    drop(ing);

    // Feste Dateien des WAL: Öffnen scheitert.
    for name in ["LOCK", "durable", "00000000000000ff.wal"] {
        let t = TempDir::new();
        let v = victim(&t);
        fs::create_dir(t.0.join(WAL_DIR)).unwrap();
        symlink(&v, t.0.join(WAL_DIR).join(name)).unwrap();
        assert!(
            matches!(Ingestor::open(&t.0, quiet()), Err(IngestError::Symlink(_))),
            "{name}"
        );
        whole(&v);
    }
}

/// Eine Pipe statt einer Datei hielt `open` für immer an; ein Link gab eine fremde Datei als eigene aus.
#[test]
fn only_regular_files_are_opened() {
    let name = "s0000000000000001-0000000000000001.parquet";
    for kind in ["link", "pipe", "dir"] {
        for at in [
            format!("a/{TABLE_DIR}/{name}"),
            format!("{WAL_DIR}/0000000000000001.wal"),
        ] {
            let t = TempDir::new();
            let ing = Ingestor::open(&t.0, quiet()).unwrap();
            put(&ing, "b", 1);
            ing.flush().unwrap();
            let theirs = files(&ing, "b")[0].0.clone();
            drop(ing);
            let p = t.0.join(at);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            let _ = fs::remove_file(&p);
            match kind {
                "link" => symlink(theirs, &p).unwrap(),
                "dir" => fs::create_dir(&p).unwrap(),
                _ => assert!(std::process::Command::new("mkfifo").arg(&p).status().unwrap().success()),
            }
            let root = t.0.clone();
            let r = within(kind, move || Ingestor::open(&root, quiet()).map(drop));
            assert!(
                matches!(r, Err(IngestError::Symlink(_))),
                "{kind} {}: {r:?}",
                p.display()
            );
        }
    }
}

/// Unicode, das nach einer Normalisierung zu Punkten oder Schrägstrichen würde, URL-Kodierung, beide Arten
/// von Trennzeichen und unsichtbare Zeichen.
#[test]
fn no_spelling_of_a_path_is_a_tenant() {
    for bad in [
        "%2e%2e%2fb",
        "..%2fb",
        "b%00",
        "‥",
        "․․",
        "．．／b",
        "a∕b",
        "a⁄b",
        "a＼b",
        "..\\b",
        "C:b",
        "b\u{200b}",
        "\u{202e}b",
        "b\u{301}",
        "ｂ",
        "а",
        "b\r",
        "b\n",
        "b\0.parquet",
        "~",
        "$HOME",
        "b;",
        "b|",
        "b\u{feff}",
    ] {
        assert!(matches!(TenantId::new(bad), Err(IngestError::InvalidTenant)), "{bad:?}");
    }
}

/// Damit der Test oben über die Spaltenart nichts verschweigt: auch Typen und Reihenfolge zählen.
#[test]
fn columns_of_another_type_are_refused() {
    let t = TempDir::new();
    let ing = Ingestor::open(&t.0, quiet()).unwrap();
    let ts: ArrayRef = Arc::new(Int64Array::from(vec![1]));
    let rows = RecordBatch::try_from_iter([("ts_ms", ts)]).unwrap();
    assert!(matches!(
        ing.submit_columns(&tenant("a"), rows),
        Err(IngestError::Schema)
    ));
}

/// Dateien verschiedener Mandanten heißen gleich. Zeigte das Verzeichnis nach dem Verdichten auf den Nachbarn,
/// traf das Aufräumen dessen Dateien.
#[test]
fn cleaning_up_after_a_merge_does_not_follow_a_link() {
    let t = TempDir::new();
    let cfg = Config {
        delete_grace: Duration::from_millis(500),
        ..quiet()
    };
    let ing = Ingestor::open(&t.0, cfg).unwrap();
    for _ in 0..2 {
        put(&ing, "a", 1);
        ing.flush().unwrap();
    }
    ing.compact().unwrap();
    assert_eq!(ing.snapshot(&tenant("a")).files.len(), 1);
    fs::rename(t.0.join("a"), t.0.join(".weg")).unwrap();
    let old = fs::read_dir(t.0.join(".weg").join(TABLE_DIR)).unwrap();
    let theirs = t.0.join("b").join(TABLE_DIR);
    fs::create_dir_all(&theirs).unwrap();
    let names: Vec<_> = old.map(|e| e.unwrap().file_name()).collect();
    assert_eq!(names.len(), 3, "zwei ersetzte und die neue");
    names.iter().for_each(|n| fs::write(theirs.join(n), b"b").unwrap());
    symlink(t.0.join("b"), t.0.join("a")).unwrap();
    std::thread::sleep(Duration::from_millis(1200));
    assert!(names.iter().all(|n| theirs.join(n).exists()));
    assert!(ing.background_error().is_some());
}
