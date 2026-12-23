//! Verhalten des Speichers: Bi-Temporalität, Inhaltsadressierung, Wiederöffnen,
//! Suche, Header-Ablehnung, Absturzsicherheit.

mod common;

use std::io::{BufRead, BufReader, Seek, SeekFrom, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use common::{payload_for, vector_for, Corpus, TempDir};
use cortex_store::{tenant_dir, CrashPoint, Filter, Options, Query, Store, StoreError, TopK, WriteBatch, OPEN};

const DIM: u32 = 64;

fn opts() -> Options {
    Options {
        chunk_rows: 64,
        ..Options::new(DIM)
    }
}

#[test]
fn put_get_payload_roundtrip_and_reopen() {
    let t = TempDir::new("roundtrip");
    let dir = t.path().join("brain");
    {
        let mut s = Store::open(&dir, opts()).unwrap();
        let mut b = WriteBatch::new();
        for i in 0..150u64 {
            b.put(
                &format!("k{i}"),
                &payload_for(i as usize),
                &vector_for(i, DIM as usize),
                i as i64,
                1000 + i as i64,
            );
        }
        let ids = s.apply(&b).unwrap();
        assert_eq!(ids, (0..150).collect::<Vec<_>>());
        assert_eq!(s.len(), 150);
        s.close().unwrap();
    }
    let s = Store::open(&dir, opts()).unwrap();
    assert!(
        s.open_timings().repair.is_none(),
        "sauber geschlossen -> keine Reparatur"
    );
    assert_eq!(s.len(), 150);
    for i in [0u64, 63, 64, 149] {
        let e = s.entry(i).unwrap().unwrap();
        assert_eq!(e.key, format!("k{i}"));
        assert_eq!(
            (e.valid_from, e.valid_until, e.recorded_at),
            (i as i64, OPEN, 1000 + i as i64)
        );
        assert_eq!(s.payload(i).unwrap().unwrap(), payload_for(i as usize));
    }
    assert!(s.entry(150).unwrap().is_none());
    s.verify().unwrap();
    // 150 Chunkzeilen bei 64 pro Chunk -> 3 Chunks, letzter teilweise belegt.
    let chunks: Vec<_> = s.chunks().map(|c| (c.first_row, c.rows)).collect();
    assert_eq!(chunks, vec![(0, 64), (64, 64), (128, 22)]);
}

#[test]
fn bitemporal_supersession_and_as_of() {
    let t = TempDir::new("bitemp");
    let mut s = Store::open(t.path(), opts()).unwrap();
    let v = vector_for(1, DIM as usize);
    let mut b = WriteBatch::new();
    b.put("user:city", b"Berlin", &v, 100, 1);
    s.apply(&b).unwrap();
    let mut b = WriteBatch::new();
    b.put("user:city", b"Hamburg", &v, 200, 2);
    s.apply(&b).unwrap();
    // Rückwirkende Korrektur: gleiche Gültigkeit wie die aktuelle Fassung -> diese wird leer.
    let mut b = WriteBatch::new();
    b.put("user:city", b"Hamburg-Altona", &v, 200, 3);
    s.apply(&b).unwrap();

    let h = s.history("user:city").unwrap();
    assert_eq!(h.len(), 3);
    assert_eq!(
        (h[0].valid_from, h[0].valid_until, h[0].superseded_by),
        (100, 200, Some(1))
    );
    assert_eq!(
        (h[1].valid_from, h[1].valid_until, h[1].superseded_by),
        (200, 200, Some(2))
    );
    assert_eq!(
        (h[2].valid_from, h[2].valid_until, h[2].superseded_by),
        (200, OPEN, None)
    );
    assert_eq!(s.as_of("user:city", 150).unwrap().unwrap().id, 0);
    assert_eq!(s.as_of("user:city", 250).unwrap().unwrap().id, 2);
    assert!(s.as_of("user:city", 50).unwrap().is_none());
    assert_eq!(s.latest("user:city").unwrap().unwrap().id, 2);

    // Rückzug beendet die Gültigkeit, die Geschichte bleibt.
    let mut b = WriteBatch::new();
    b.retract("user:city", 300).retract("gibt-es-nicht", 1);
    s.apply(&b).unwrap();
    assert!(s.as_of("user:city", 301).unwrap().is_none());
    assert_eq!(s.as_of("user:city", 299).unwrap().unwrap().id, 2);

    // Die Zeitspalten im Slab filtern die Suche ohne redb.
    let q = Query::new(&v);
    let mut cand = TopK::new(10);
    let ids = |s: &Store, f, c: &mut TopK| {
        s.scan_hamming(&q, f, c).unwrap();
        let mut v: Vec<u64> = c.hits().iter().map(|h| h.id).collect();
        v.sort();
        v
    };
    assert_eq!(ids(&s, Filter::All, &mut cand), vec![0, 1, 2]);
    assert_eq!(ids(&s, Filter::Current, &mut cand), Vec::<u64>::new());
    assert_eq!(ids(&s, Filter::ValidAt(150), &mut cand), vec![0]);
    assert_eq!(ids(&s, Filter::ValidAt(250), &mut cand), vec![2]);
    s.verify().unwrap();
}

#[test]
fn same_content_is_stored_once() {
    let t = TempDir::new("dedupe");
    let mut s = Store::open(t.path(), opts()).unwrap();
    let mut b = WriteBatch::new();
    for i in 0..100u64 {
        b.put(
            &format!("k{i}"),
            b"identischer Inhalt",
            &vector_for(i, DIM as usize),
            0,
            0,
        );
    }
    b.put("anders", b"anderer Inhalt", &vector_for(999, DIM as usize), 0, 0);
    s.apply(&b).unwrap();
    let st = s.stats().unwrap();
    assert_eq!((st.rows, st.blobs), (101, 2));
    let r = s.verify().unwrap();
    assert_eq!(r.blobs, 2);
    let e0 = s.entry(0).unwrap().unwrap();
    let e1 = s.entry(57).unwrap().unwrap();
    assert_eq!(e0.content_hash, e1.content_hash);
}

#[test]
fn large_payload_is_zstd_small_one_stays_raw() {
    let t = TempDir::new("zstd");
    let mut s = Store::open(t.path(), opts()).unwrap();
    let big: Vec<u8> = (0..20_000)
        .map(|i| b"Fehler E42 beim Build; Cache leeren. "[i % 37])
        .collect();
    let small = b"kurz".to_vec();
    assert!(cortex_store::blob_is_compressed(&big));
    assert!(!cortex_store::blob_is_compressed(&small));
    let mut b = WriteBatch::new();
    b.put("big", &big, &vector_for(0, DIM as usize), 0, 0);
    b.put("small", &small, &vector_for(1, DIM as usize), 0, 0);
    s.apply(&b).unwrap();
    let st = s.stats().unwrap();
    assert!(
        st.blob_bytes < 2_000,
        "20 kB Wiederholung muss stark schrumpfen, war {}",
        st.blob_bytes
    );
    assert_eq!(s.payload(0).unwrap().unwrap(), big);
    assert_eq!(s.payload(1).unwrap().unwrap(), small);
    s.verify().unwrap();
}

#[test]
fn search_finds_exact_vector_first() {
    let t = TempDir::new("search");
    let c = Corpus::new(7, 500, DIM as usize, 8);
    let mut s = Store::open(t.path(), opts()).unwrap();
    let mut b = WriteBatch::new();
    for (i, v) in c.vectors.iter().enumerate() {
        b.put(&format!("k{i}"), &payload_for(i), v, 0, 0);
    }
    s.apply(&b).unwrap();
    let mut cand = TopK::new(50);
    let mut out = TopK::new(5);
    for id in [0usize, 123, 499] {
        let q = Query::new(&c.vectors[id]);
        s.search(&q, Filter::Current, &mut cand, &mut out).unwrap();
        assert_eq!(out.hits()[0].id, id as u64, "Eintrag {id} muss sich selbst finden");
        assert!(
            (out.hits()[0].score - 1.0).abs() < 0.05,
            "Skalarprodukt ~1, war {}",
            out.hits()[0].score
        );
    }
    // Falsche Dimension wird abgelehnt.
    let q = Query::new(&[1.0; 3]);
    assert!(matches!(
        s.search(&q, Filter::All, &mut cand, &mut out),
        Err(StoreError::InvalidInput(_))
    ));
}

#[test]
fn invalid_inputs_are_rejected_without_side_effects() {
    let t = TempDir::new("invalid");
    let mut s = Store::open(t.path(), opts()).unwrap();
    let mut b = WriteBatch::new();
    b.put("a", b"x", &vector_for(0, DIM as usize), 0, 0);
    b.put("b", b"x", &[0.0; 3], 0, 0);
    assert!(matches!(s.apply(&b), Err(StoreError::InvalidInput(_))));
    let mut b = WriteBatch::new();
    let mut v = vector_for(0, DIM as usize);
    v[3] = f32::NAN;
    b.put("a", b"x", &v, 0, 0);
    assert!(matches!(s.apply(&b), Err(StoreError::InvalidInput(_))));
    assert_eq!(s.len(), 0);
    s.verify().unwrap();
}

#[test]
fn tenants_are_separate_directories_and_names_are_checked() {
    let t = TempDir::new("tenant");
    let mut a = Store::open_tenant(t.path(), "inst-a", opts()).unwrap();
    let b = Store::open_tenant(t.path(), "inst-b", opts()).unwrap();
    let mut wb = WriteBatch::new();
    wb.put("k", b"nur in a", &vector_for(0, DIM as usize), 0, 0);
    a.apply(&wb).unwrap();
    assert_eq!((a.len(), b.len()), (1, 0));
    assert!(t.path().join("inst-a").join("vectors.slab").exists());
    for bad in ["", "..", "../x", "a/b", ".hidden", "a b"] {
        assert!(
            matches!(tenant_dir(t.path(), bad), Err(StoreError::InvalidTenant)),
            "{bad:?}"
        );
    }
}

#[test]
fn second_open_is_locked_and_dim_is_checked() {
    let t = TempDir::new("lock");
    let s = Store::open(t.path(), opts()).unwrap();
    assert!(matches!(Store::open(t.path(), opts()), Err(StoreError::Locked)));
    drop(s);
    assert!(matches!(
        Store::open(t.path(), Options::new(128)),
        Err(StoreError::DimMismatch {
            stored: 64,
            requested: 128
        })
    ));
    Store::open(t.path(), opts()).unwrap();
}

/// Schreibt `n` Bytes ab `off` in die Slab-Datei des Mandanten.
fn poke(dir: &std::path::Path, off: u64, bytes: &[u8]) {
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .open(dir.join("vectors.slab"))
        .unwrap();
    f.seek(SeekFrom::Start(off)).unwrap();
    f.write_all(bytes).unwrap();
}

fn filled(tag: &str) -> TempDir {
    let t = TempDir::new(tag);
    let mut s = Store::open(t.path(), opts()).unwrap();
    let mut b = WriteBatch::new();
    for i in 0..10u64 {
        b.put(&format!("k{i}"), b"p", &vector_for(i, DIM as usize), 0, 0);
    }
    s.apply(&b).unwrap();
    s.close().unwrap();
    t
}

#[test]
fn broken_header_is_rejected_cleanly() {
    // Ein gekipptes Bit im Zeilenzähler: Prüfsumme greift.
    let t = filled("hdr-sum");
    poke(t.path(), 80, &[0xFF]);
    assert!(matches!(Store::open(t.path(), opts()), Err(StoreError::HeaderChecksum)));

    let t = filled("hdr-magic");
    poke(t.path(), 0, b"NOTASLAB");
    assert!(matches!(Store::open(t.path(), opts()), Err(StoreError::BadMagic)));

    let t = filled("hdr-ver");
    poke(t.path(), 8, &2u32.to_le_bytes());
    assert!(matches!(
        Store::open(t.path(), opts()),
        Err(StoreError::UnsupportedVersion(2))
    ));

    // Abgeschnittene Datei: Kopf sagt 1 Chunk, Datei ist kürzer.
    let t = filled("hdr-trunc");
    let f = std::fs::OpenOptions::new()
        .write(true)
        .open(t.path().join("vectors.slab"))
        .unwrap();
    f.set_len(4096 + 100).unwrap();
    drop(f);
    assert!(matches!(
        Store::open(t.path(), opts()),
        Err(StoreError::Truncated { .. })
    ));

    let t = filled("hdr-tiny");
    let f = std::fs::OpenOptions::new()
        .write(true)
        .open(t.path().join("vectors.slab"))
        .unwrap();
    f.set_len(10).unwrap();
    drop(f);
    assert!(matches!(
        Store::open(t.path(), opts()),
        Err(StoreError::Truncated { .. })
    ));

    // Nichts davon darf in einen Panic laufen; ein unversehrter Mandant öffnet weiter.
    let t = filled("hdr-ok");
    Store::open(t.path(), opts()).unwrap().verify().unwrap();
}

fn batch(from: u64, n: u64, supersede_every: u64) -> WriteBatch {
    let mut b = WriteBatch::new();
    for i in from..from + n {
        // Jeder `supersede_every`-te Eintrag verdrängt eine frühere Fassung.
        let key = if supersede_every > 0 && i % supersede_every == 0 && i > 0 {
            format!("k{}", i / 2)
        } else {
            format!("k{i}")
        };
        b.put(
            &key,
            &payload_for(i as usize),
            &vector_for(i, DIM as usize),
            i as i64,
            i as i64,
        );
    }
    b
}

#[test]
fn crash_before_commit_keeps_old_state() {
    let t = TempDir::new("crash-before");
    let mut s = Store::open(t.path(), opts()).unwrap();
    s.apply(&batch(0, 100, 3)).unwrap();
    let before = s.verify().unwrap();
    s.apply_and_crash(&batch(100, 100, 3), CrashPoint::BeforeCommit)
        .unwrap();

    let s = Store::open(t.path(), opts()).unwrap();
    assert!(s.open_timings().repair.is_some(), "Kopf war dirty -> Reparatur");
    assert_eq!(s.len(), 100, "nicht bestätigte Zeilen zählen nicht");
    assert_eq!(s.verify().unwrap(), before);
}

#[test]
fn crash_after_commit_is_repaired() {
    let t = TempDir::new("crash-after");
    let mut s = Store::open(t.path(), opts()).unwrap();
    s.apply(&batch(0, 100, 3)).unwrap();
    // Verdrängt Fassungen aus dem ersten Batch; deren valid_until im Slab bleibt alt.
    s.apply_and_crash(&batch(100, 100, 3), CrashPoint::AfterCommit).unwrap();

    let mut s = Store::open(t.path(), opts()).unwrap();
    assert!(s.open_timings().repair.is_some());
    assert_eq!(s.len(), 200);
    s.verify().unwrap();
    // Die Suche sieht den reparierten Zustand: verdrängte Fassungen sind nicht "Current".
    let superseded = (0..200)
        .filter(|&i| s.entry(i).unwrap().unwrap().superseded_by.is_some())
        .count();
    assert!(superseded > 0);
    let q = Query::new(&vector_for(0, DIM as usize));
    let mut c = TopK::new(1000);
    s.scan_hamming(&q, Filter::Current, &mut c).unwrap();
    assert_eq!(c.hits().len(), 200 - superseded);
    // Weiter schreibbar, danach sauber.
    s.apply(&batch(200, 10, 0)).unwrap();
    s.close().unwrap();
    let s = Store::open(t.path(), opts()).unwrap();
    assert!(s.open_timings().repair.is_none());
    assert_eq!(s.verify().unwrap().entries, 210);
}

/// Kindprozess für `crash_by_sigkill`: schreibt endlos Batches und meldet jede Bestätigung.
#[test]
fn crash_child_worker() {
    let Ok(dir) = std::env::var("CORTEX_STORE_CRASH_DIR") else {
        return;
    };
    let mut s = Store::open(std::path::Path::new(&dir), opts()).unwrap();
    let mut out = std::io::stdout();
    loop {
        let from = s.len();
        s.apply(&batch(from, 37, 4)).unwrap();
        writeln!(out, "COMMITTED {}", s.len()).unwrap();
        out.flush().unwrap();
    }
}

#[test]
fn crash_by_sigkill_mid_write_reopens_consistent() {
    let t = TempDir::new("sigkill");
    let exe = std::env::current_exe().unwrap();
    for round in 0..3 {
        let mut child = Command::new(&exe)
            .args(["--exact", "crash_child_worker", "--nocapture", "--test-threads=1"])
            .env("CORTEX_STORE_CRASH_DIR", t.path())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        let mut confirmed = 0u64;
        let mut seen = 0;
        let deadline = Instant::now() + Duration::from_secs(60);
        while seen < 5 + round * 3 && Instant::now() < deadline {
            let Some(Ok(l)) = lines.next() else { break };
            if let Some(n) = l.strip_prefix("COMMITTED ") {
                confirmed = n.trim().parse().unwrap();
                seen += 1;
            }
        }
        child.kill().unwrap(); // SIGKILL: kein Drop, kein sauberes Schließen
        child.wait().unwrap();
        assert!(seen > 0, "Kindprozess hat nichts bestätigt");

        let s = Store::open(t.path(), opts()).unwrap();
        // Alles Bestätigte ist da; höchstens ein weiterer Batch kam noch durch.
        assert!(
            s.len() >= confirmed && s.len() <= confirmed + 37,
            "{} vs {confirmed}",
            s.len()
        );
        s.verify().unwrap();
        for id in [0, confirmed / 2, s.len() - 1] {
            let want = Query::new(&vector_for(id, DIM as usize));
            let mut c = TopK::new(1);
            s.scan_hamming(&want, Filter::All, &mut c).unwrap();
            assert_eq!(c.hits()[0].score, 0.0, "Bitzeile {id} unversehrt");
            assert_eq!(s.payload(id).unwrap().unwrap(), payload_for(id as usize));
        }
    }
}

#[test]
fn read_i8_matches_mmap_and_rejects_bad_input() {
    let t = TempDir::new("read-i8");
    let mut s = Store::open(t.path(), Options::new(100)).unwrap();
    let mut b = WriteBatch::new();
    for i in 0..130u64 {
        b.put(&format!("k{i}"), b"x", &vector_for(i, 100), 0, 0);
    }
    s.apply(&b).unwrap();
    let stride = s.geometry().i8_stride as usize;
    let mut buf = vec![0u8; stride];
    for c in s.chunks() {
        for i in 0..c.rows {
            let scale = s.read_i8(c.first_row + i as u64, &mut buf).unwrap();
            assert_eq!(buf, c.i8[i * stride..(i + 1) * stride]);
            assert_eq!(scale.to_le_bytes(), c.scales[i * 4..i * 4 + 4]);
        }
    }
    assert!(s.read_i8(130, &mut buf).is_err(), "hinter der letzten Zeile");
    assert!(s.read_i8(0, &mut buf[1..]).is_err(), "falsche Pufferlänge");
}

/// Der Lesestand bleibt bei seinem Inhalt, egal was danach geschrieben wird. Schließt der
/// Speicher, meldet er einen Fehler und steht dem Wiederöffnen nicht im Weg.
#[test]
fn snapshot_is_isolated_and_ends_with_the_store() {
    let t = TempDir::new("snapshot");
    let v = vector_for(1, 8);
    let mut s = Store::open(t.path(), Options::new(8)).unwrap();
    let mut b = WriteBatch::new();
    b.put("a", b"alt", &v, 1, 1);
    s.apply(&b).unwrap();
    let snap = s.snapshot().unwrap();
    let mut b = WriteBatch::new();
    b.put("a", b"neu", &v, 2, 2).put("b", b"dazu", &v, 2, 2);
    s.apply(&b).unwrap();

    let mut seen = Vec::new();
    snap.for_each(|e, p| -> cortex_store::Result<()> {
        seen.push((e.key, e.valid_until, p));
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, [("a".to_string(), cortex_store::OPEN, b"alt".to_vec())]);
    assert_eq!((snap.len(), snap.epoch()), (1, 1));

    s.close().unwrap();
    assert!(snap.for_each(|_, _| -> cortex_store::Result<()> { Ok(()) }).is_err());
    assert_eq!(Store::open(t.path(), Options::new(8)).unwrap().len(), 3);
}
