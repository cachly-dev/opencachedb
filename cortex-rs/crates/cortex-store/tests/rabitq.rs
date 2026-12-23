//! RaBitQ-Index und Deskriptor-Tabelle: richtige Antworten auch bei fehlenden,
//! zu kurzen und beschädigten Dateien.

mod common;

use std::path::Path;

use common::{dot, vector_for, Corpus, Rng, TempDir};
use cortex_store::rabitq::{Frame, RabitqBlocks, Rotation};
use cortex_store::{
    BrainTable, Filter, Options, PageCacheBudget, RabitqParams, RabitqQuery, RabitqScratch, RabitqStats, Store,
    StoreError, TopK, WriteBatch,
};

const DIM: usize = 384;

fn fill(s: &mut Store, c: &Corpus, range: std::ops::Range<usize>) {
    let mut b = WriteBatch::new();
    for i in range {
        // Jede zwanzigste Zeile verdrängt eine frühere Fassung.
        let key = if i % 20 == 19 { i / 3 } else { i };
        b.put(&format!("k{key}"), b"x", &c.vectors[i], i as i64, 0);
    }
    s.apply(&b).unwrap();
}

fn store(tag: &str, n: usize) -> (TempDir, Corpus, Store) {
    let t = TempDir::new(tag);
    let c = Corpus::new(11, n, DIM, 16);
    let mut s = Store::open(t.path(), Options::new(DIM as u32)).unwrap();
    fill(&mut s, &c, 0..n);
    (t, c, s)
}

fn ids(t: &TopK) -> Vec<u64> {
    t.hits().iter().map(|h| h.id).collect()
}

fn coded(s: &Store, v: &[f32], f: Filter, k: usize) -> (Vec<u64>, RabitqStats) {
    let mut out = TopK::new(k);
    let q = s.rabitq_query(v).unwrap();
    let st = s
        .search_rabitq(&q, f, RabitqParams::default(), &mut RabitqScratch::default(), &mut out)
        .unwrap();
    (ids(&out), st)
}

/// Vollständiges int8-Ranking: Hamming mit so vielen Kandidaten wie Zeilen.
fn full_int8(s: &Store, v: &[f32], f: Filter, k: usize) -> Vec<u64> {
    let (mut cand, mut out) = (TopK::new(s.len() as usize), TopK::new(k));
    s.search(&cortex_store::Query::new(v), f, &mut cand, &mut out).unwrap();
    ids(&out)
}

fn agreement(s: &Store, queries: &[Vec<f32>], f: Filter) -> f64 {
    let hit: usize = queries
        .iter()
        .map(|q| {
            let want = full_int8(s, q, f, 10);
            coded(s, q, f, 10).0.iter().filter(|i| want.contains(i)).count()
        })
        .sum();
    hit as f64 / (queries.len() * 10) as f64
}

fn flip(path: &Path, at: u64) {
    use std::io::{Read, Seek, SeekFrom, Write};
    let mut f = std::fs::OpenOptions::new().read(true).write(true).open(path).unwrap();
    let mut b = [0u8];
    f.seek(SeekFrom::Start(at)).unwrap();
    f.read_exact(&mut b).unwrap();
    f.seek(SeekFrom::Start(at)).unwrap();
    f.write_all(&[b[0] ^ 0x41]).unwrap();
}

#[test]
fn matches_the_full_int8_ranking_and_survives_growth_and_reopen() {
    let n = 3000;
    let (t, c, mut s) = store("rbq-eq", n);
    let queries: Vec<Vec<f32>> = (0..30)
        .map(|i| vector_for(i, DIM))
        .chain(c.vectors[..30].to_vec())
        .collect();

    // Ohne Index: identisch, alles int8.
    let (got, st) = coded(&s, &queries[0], Filter::All, 10);
    assert_eq!(got, full_int8(&s, &queries[0], Filter::All, 10));
    assert_eq!((st.coded_rows, st.int8_rows), (0, n as u64));

    let r = s.build_rabitq().unwrap();
    assert_eq!((r.rows, r.reused, r.encoded), (3000, 0, 3));
    for f in [Filter::All, Filter::Current, Filter::ValidAt(1500)] {
        let a = agreement(&s, &queries, f);
        assert!(a >= 0.99, "{f:?}: {a}");
    }
    let (_, st) = coded(&s, &c.vectors[5], Filter::Current, 10);
    assert_eq!((st.coded_rows, st.int8_rows, st.bad_segments), (3000, 0, 0));

    // Gewachsen: der Rest läuft über int8 und wird gefunden.
    let c2 = Corpus::new(12, 500, DIM, 4);
    fill(&mut s, &c2, 0..500);
    let (got, st) = coded(&s, &c2.vectors[400], Filter::All, 1);
    assert_eq!((got[0], st.coded_rows, st.int8_rows), (3400, 3000, 500));

    // Erweitern übernimmt die vollen Segmente.
    let r = s.build_rabitq().unwrap();
    assert_eq!((r.rows, r.reused, r.encoded), (3500, 2, 2));
    s.close().unwrap();
    let s = Store::open(t.path(), Options::new(DIM as u32)).unwrap();
    assert_eq!(s.rabitq_rows(), 3500);
    assert!(agreement(&s, &queries, Filter::Current) >= 0.99);
    let r = s.scrub();
    assert!(r.bad_codes.is_empty() && r.bad_source.is_empty() && r.uncovered_rows == 0);
}

#[test]
fn edge_parameters() {
    let (_t, c, mut s) = store("rbq-edge", 100);
    s.build_rabitq().unwrap();
    // k größer als der Bestand: alle Zeilen genau einmal.
    let (mut got, _) = coded(&s, &c.vectors[0], Filter::All, 500);
    got.sort();
    assert_eq!(got, (0..100).collect::<Vec<u64>>());
    let q = s.rabitq_query(&c.vectors[0]).unwrap();
    let (mut sc, mut out) = (RabitqScratch::default(), TopK::new(5));
    for p in [
        RabitqParams {
            eps: f32::NAN,
            max_refine: 10,
        },
        RabitqParams {
            eps: -1.0,
            max_refine: 10,
        },
        RabitqParams {
            eps: 3.0,
            max_refine: 0,
        },
    ] {
        assert!(s.search_rabitq(&q, Filter::All, p, &mut sc, &mut out).is_err());
    }
    // Deckel erreicht: gemeldet, nicht verschwiegen.
    let p = RabitqParams {
        eps: 50.0,
        max_refine: 3,
    };
    let st = s.search_rabitq(&q, Filter::All, p, &mut sc, &mut out).unwrap();
    assert!(st.truncated && st.refined == 5 + 3);
    assert_eq!(out.hits()[0].id, 0);
    assert!(s.rabitq_query(&[0.0; 3]).is_err());
    let other = RabitqQuery::new(&Frame::plain(Rotation::standard(128).unwrap()), &[1.0; 128]).unwrap();
    assert!(s.search_rabitq(&other, Filter::All, p, &mut sc, &mut out).is_err());
    // Nullvektor als Anfrage.
    assert_eq!(coded(&s, &[0.0; DIM], Filter::All, 5).0.len(), 5);
    // Leerer Mandant.
    let t = TempDir::new("rbq-empty");
    let mut s = Store::open(t.path(), Options::new(DIM as u32)).unwrap();
    s.build_rabitq().unwrap();
    assert!(coded(&s, &c.vectors[0], Filter::All, 5).0.is_empty());
}

#[test]
fn a_damaged_index_never_changes_answers_and_heals() {
    let (t, c, mut s) = store("rbq-bad", 2500);
    s.build_rabitq().unwrap();
    let q = &c.vectors[77];
    let want = full_int8(&s, q, Filter::Current, 10);
    s.close().unwrap();
    let path = t.path().join("vectors.rbq");
    let good = std::fs::read(&path).unwrap();
    let mut r = Rng(99);
    let len = good.len() as u64;
    // Kopf, Tabelle, Daten: je Lauf ein Byte. Dazu abgeschnittene Dateien.
    let spots = (0..88).chain((0..40).map(|_| r.next_u64() % len));
    for at in spots {
        std::fs::write(&path, &good).unwrap();
        flip(&path, at);
        let s = Store::open(t.path(), Options::new(DIM as u32)).unwrap();
        let (got, st) = coded(&s, q, Filter::Current, 10);
        assert!(
            st.bad_segments == 1 || s.rabitq_rows() == 0,
            "Byte {at} blieb unbemerkt"
        );
        assert!(got.iter().filter(|i| want.contains(i)).count() >= 9, "Byte {at}");
        assert_eq!(got[0], 77);
    }
    for cut in [0, 1, 63, 64, 100, good.len() / 2, good.len() - 1] {
        std::fs::write(&path, &good[..cut]).unwrap();
        let s = Store::open(t.path(), Options::new(DIM as u32)).unwrap();
        assert_eq!(s.rabitq_rows(), 0);
        assert_eq!(coded(&s, q, Filter::Current, 10).0, want);
    }
    // Heilen: nur das beschädigte Segment wird neu kodiert, die Datei ist danach bitgleich.
    std::fs::write(&path, &good).unwrap();
    flip(&path, len / 2);
    std::fs::write(t.path().join("vectors.rbq.tmp"), b"Rest eines Absturzes").unwrap();
    let mut s = Store::open(t.path(), Options::new(DIM as u32)).unwrap();
    assert!(!t.path().join("vectors.rbq.tmp").exists());
    assert_eq!(s.scrub().bad_codes, vec![1]);
    let r = s.build_rabitq().unwrap();
    assert_eq!((r.reused, r.encoded), (2, 1));
    assert!(s.scrub().bad_codes.is_empty());
    assert_eq!(std::fs::read(&path).unwrap(), good);
}

#[test]
fn slab_bit_rot_is_reported_and_not_laundered() {
    let (t, c, mut s) = store("rbq-src", 2500);
    s.build_rabitq().unwrap();
    let g = s.geometry();
    s.close().unwrap();
    let slab = t.path().join("vectors.slab");
    // Zeile 1500 (Segment 1): Skala wird NaN. Zeile 3: ein int8-Wert kippt.
    let scale = g.chunk_base(0) + g.off_scale + 1500 * 4;
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut f = std::fs::OpenOptions::new().write(true).open(&slab).unwrap();
        f.seek(SeekFrom::Start(scale)).unwrap();
        f.write_all(&f32::NAN.to_le_bytes()).unwrap();
    }
    flip(&slab, g.chunk_base(0) + g.off_i8 + 3 * u64::from(g.i8_stride));
    let mut s = Store::open(t.path(), Options::new(DIM as u32)).unwrap();
    assert_eq!(s.scrub().bad_source, vec![0, 1]);
    // NaN darf keine Suche anführen, weder die alte noch die neue.
    assert_eq!(full_int8(&s, &c.vectors[42], Filter::All, 5)[0], 42);
    assert_eq!(coded(&s, &c.vectors[42], Filter::All, 5).0[0], 42);
    // Auch ein erzwungener Neubau übernimmt den Schaden nicht als neue Wahrheit.
    flip(&t.path().join("vectors.rbq"), 5000);
    let r = s.build_rabitq().unwrap();
    assert_eq!(r.source_damaged, vec![0]);
    assert_eq!(s.scrub().bad_source, vec![0, 1]);
}

#[test]
fn index_from_a_longer_history_is_dropped() {
    let (t, _c, mut s) = store("rbq-old", 1500);
    s.build_rabitq().unwrap();
    s.close().unwrap();
    let (u, c, s) = store("rbq-new", 200);
    s.close().unwrap();
    let foreign = u.path().join("vectors.rbq");
    std::fs::copy(t.path().join("vectors.rbq"), &foreign).unwrap();
    let s = Store::open(u.path(), Options::new(DIM as u32)).unwrap();
    assert_eq!(s.rabitq_rows(), 0);
    assert!(
        !foreign.exists(),
        "bliebe sie liegen, würde sie nach Wachstum wieder passen"
    );
    assert_eq!(coded(&s, &c.vectors[9], Filter::All, 1).0, vec![9]);
}

/// `gamma` ist eine Streuung, keine Garantie: gemessen, nicht behauptet.
#[test]
fn bound_is_statistical_and_calibrated() {
    let c = Corpus::new(5, 2000, DIM, 8);
    let frame = Frame::plain(Rotation::standard(DIM as u32).unwrap());
    let set = RabitqBlocks::build(&frame, c.vectors.iter().map(Vec::as_slice)).unwrap();
    let (mut est, mut ub) = (Vec::new(), Vec::new());
    let mut miss = |eps: f32| {
        let mut m = 0usize;
        for q in c.vectors.iter().step_by(50) {
            let rq = RabitqQuery::new(&frame, q).unwrap();
            set.estimate(&rq, eps, &mut est, &mut ub).unwrap();
            m += c.vectors.iter().zip(&ub).filter(|(x, &u)| dot(q, x) > u + 1e-5).count();
        }
        m as f64 / (40.0 * 2000.0)
    };
    let (narrow, wide) = (miss(1.9), miss(3.0));
    // Einseitig normalverteilt wären es 2,9 % und 0,13 %.
    assert!((0.005..0.05).contains(&narrow), "eps 1,9: {narrow}");
    assert!(wide < 0.005, "eps 3: {wide}");
}

fn brain(root: &Path, name: &str, n: u64) -> Store {
    let mut s = Store::open_tenant(root, name, Options::new(128)).unwrap();
    let mut b = WriteBatch::new();
    for i in 0..n {
        b.put(&format!("k{i}"), b"x", &vector_for(i, 128), i as i64, 0);
    }
    s.apply(&b).unwrap();
    s
}

#[test]
fn brains_rest_wake_and_respect_the_budget() {
    let t = TempDir::new("table");
    let (mut table, r) = BrainTable::open(t.path()).unwrap();
    assert!(!r.table_reset && table.is_empty());
    let mut size = 0;
    for (i, name) in ["a", "b", "c"].into_iter().enumerate() {
        let d = table.rest(brain(t.path(), name, 40), i as i64).unwrap();
        assert_eq!((d.rows, d.dim, d.last_used), (40, 128, i as i64));
        assert!(d.rabitq_bytes > 0);
        size = d.mapped_bytes();
    }
    assert!(matches!(BrainTable::open(t.path()), Err(StoreError::Locked)));
    let mut budget = PageCacheBudget::new(2 * size + size / 2);
    let mut awake = std::collections::HashMap::new();
    for name in ["a", "b", "c"] {
        let s = table.wake(name).unwrap();
        assert_eq!(coded(&s, &vector_for(7, 128), Filter::Current, 1).0, vec![7]);
        assert_eq!(
            s.mapped_bytes().unwrap(),
            table.get(name).unwrap().unwrap().mapped_bytes()
        );
        for v in budget.touch(name, s.mapped_bytes().unwrap()) {
            table.rest(awake.remove(&v).unwrap(), 9).unwrap();
        }
        awake.insert(name.to_string(), s);
    }
    assert_eq!((awake.len(), budget.awake()), (2, 2));
    assert_eq!(table.get("a").unwrap().unwrap().last_used, 9);
    assert!(matches!(table.wake("fehlt"), Err(StoreError::Io(_))));
    assert!(!t.path().join("fehlt").exists());
    assert!(matches!(table.wake("../a"), Err(StoreError::InvalidTenant)));
    // Offene Brains werden beim Abgleich übersprungen, nicht als kaputt gemeldet.
    let mut b = WriteBatch::new();
    b.put("neu", b"x", &vector_for(99, 128), 99, 0);
    awake.get_mut("b").unwrap().apply(&b).unwrap();
    let r = table.recover().unwrap();
    assert_eq!((r.busy, r.failed.len(), r.rebuilt), (1, 0, 0));
    assert_eq!(table.len(), 3);
}

#[test]
fn table_recovers_from_any_damage() {
    let t = TempDir::new("table-bad");
    let names: Vec<String> = (0..12).map(|i| format!("inst-{i}")).collect();
    {
        let (mut table, _) = BrainTable::open(t.path()).unwrap();
        for n in &names {
            table.rest(brain(t.path(), n, 3), 5).unwrap();
        }
        table.sync().unwrap();
    }
    let path = t.path().join(".brains.cxd");
    let good = std::fs::read(&path).unwrap();
    let mut r = Rng(3);
    for round in 0..60 {
        let mut b = good.clone();
        match round % 4 {
            // Einzelne Bytes in belegten Slots.
            0 => (0..5).for_each(|_| b[4096 + (r.next_u64() % (12 * 512)) as usize] ^= 0x10),
            // Abgerissener Slot: nur die vordere Hälfte ist neu.
            1 => b[4096 + 256..4096 + 512].fill(0),
            // Abgeschnitten, auch mitten im Kopf.
            2 => b.truncate((r.next_u64() % (4096 + 13 * 512)) as usize),
            // Kopf zerstört, Slots voller Zufall.
            _ => b.iter_mut().for_each(|x| *x = r.next_u64() as u8),
        }
        std::fs::write(&path, &b).unwrap();
        let (mut table, _) = BrainTable::open(t.path()).unwrap();
        // Aufwachen hängt nicht vom Deskriptor ab.
        assert_eq!(table.wake("inst-0").unwrap().len(), 3);
        let rep = table.recover().unwrap();
        assert!(rep.failed.is_empty(), "{rep:?}");
        assert_eq!(table.len(), 12, "Runde {round}");
        for n in &names {
            assert_eq!(table.get(n).unwrap().unwrap().rows, 3);
        }
    }
    // Verwaister Deskriptor, kaputtes Brain, nicht sauber geschlossenes Brain.
    std::fs::remove_dir_all(t.path().join("inst-3")).unwrap();
    std::fs::write(t.path().join("inst-4/vectors.slab"), b"Schrott").unwrap();
    flip(&t.path().join("inst-5/vectors.slab"), 100);
    let mut b = WriteBatch::new();
    b.put("z", b"x", &vector_for(1, 128), 1, 0);
    brain(t.path(), "inst-6", 1)
        .apply_and_crash(&b, cortex_store::CrashPoint::AfterCommit)
        .unwrap();
    let (mut table, _) = BrainTable::open(t.path()).unwrap();
    let rep = table.recover().unwrap();
    let mut failed: Vec<&str> = rep.failed.iter().map(|f| f.0.as_str()).collect();
    failed.sort();
    assert_eq!(failed, ["inst-4", "inst-5"]);
    assert_eq!((rep.orphans, table.get("inst-3").unwrap()), (1, None));
    assert_eq!(table.get("inst-6").unwrap().unwrap().rows, 5);
    let again = table.recover().unwrap();
    assert_eq!((again.rebuilt, again.orphans), (0, 0));
}

#[test]
fn table_put_remove_at_scale() {
    let t = TempDir::new("table-many");
    let (mut table, _) = BrainTable::open(t.path()).unwrap();
    let mut d = table.rest(brain(t.path(), "x", 1), 0).unwrap();
    for i in 0..5000u64 {
        d.tenant = format!("t{i}");
        d.rows = i;
        table.put(&d).unwrap();
        if i % 3 == 0 {
            assert!(table.remove(&format!("t{i}")));
            assert!(!table.remove(&format!("t{i}")));
        }
    }
    let live = 1 + (0..5000).filter(|i| i % 3 != 0).count();
    let check = |table: &BrainTable| {
        assert_eq!((table.len(), table.iter().count()), (live, live));
        for i in 0..5000u64 {
            let got = table.get(&format!("t{i}")).unwrap().map(|d| d.rows);
            assert_eq!(got, (i % 3 != 0).then_some(i));
        }
    };
    check(&table);
    drop(table);
    let (table, r) = BrainTable::open(t.path()).unwrap();
    assert_eq!(r.bad_slots, 0);
    check(&table);
}

/// Der Schwerpunkt bleibt beim Erweitern stehen, wird nach Vervierfachung neu bestimmt
/// und verschwindet, sobald ein Vektor kein Einheitsvektor ist.
#[test]
fn centroid_lifecycle() {
    let shifted = |i: u64| {
        let mut v = vector_for(i, DIM);
        v.iter_mut()
            .zip(vector_for(9999, DIM))
            .for_each(|(x, o)| *x = 0.5 * *x + o);
        common::normalize(&mut v);
        v
    };
    let t = TempDir::new("rbq-center");
    let mut s = Store::open(t.path(), Options::new(DIM as u32)).unwrap();
    let put = |s: &mut Store, ids: std::ops::Range<u64>, len: f32| {
        let mut b = WriteBatch::new();
        for i in ids {
            let v: Vec<f32> = shifted(i).iter().map(|x| x * len).collect();
            b.put(&format!("k{i}"), b"x", &v, 0, 0);
        }
        s.apply(&b).unwrap();
    };
    let check = |s: &Store| {
        let qs: Vec<Vec<f32>> = (0..20).map(|i| shifted(i * 7)).collect();
        let a = agreement(s, &qs, Filter::Current);
        assert!(a >= 0.99, "{a}");
    };
    put(&mut s, 0..1100, 1.0);
    s.build_rabitq().unwrap();
    check(&s);
    let old = s.rabitq_query(&shifted(3)).unwrap();
    put(&mut s, 1100..3000, 1.0);
    let r = s.build_rabitq().unwrap();
    assert_eq!((r.reused, r.encoded), (1, 2));
    check(&s);
    let (mut sc, mut out) = (RabitqScratch::default(), TopK::new(3));
    let p = RabitqParams::default();
    assert!(s.search_rabitq(&old, Filter::All, p, &mut sc, &mut out).is_ok());

    put(&mut s, 3000..4500, 1.0);
    let r = s.build_rabitq().unwrap();
    assert_eq!((r.reused, r.encoded), (0, 5), "Schwerpunkt neu bestimmt");
    check(&s);
    let e = s.search_rabitq(&old, Filter::All, p, &mut sc, &mut out);
    assert!(
        matches!(e, Err(StoreError::InvalidInput(_))),
        "alte Anfrage auf neuem Index"
    );

    put(&mut s, 4500..4600, 2.5);
    let r = s.build_rabitq().unwrap();
    assert_eq!((r.reused, r.encoded, r.source_damaged.len()), (0, 5, 0));
    check(&s);
}
