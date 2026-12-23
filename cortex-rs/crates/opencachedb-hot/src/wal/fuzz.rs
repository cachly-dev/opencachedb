//! Property-Tests für `.records-wal`: beliebige und verstümmelte Bytes enden in Änderungen oder einem Fehler,
//! nie in Panik. [`reseal`] rechnet die Prüfsummen neu, damit auch der Teil dahinter geprüft wird.
//!
//! Mehr Fälle: `PROPTEST_CASES=100000 cargo test --release -p opencachedb-hot fuzz`.

use std::path::PathBuf;

use proptest::collection::vec;
use proptest::prelude::*;

use super::*;
use crate::{codec, Config, HotStore, WAL_DIR};
use opencachedb_ingest::{EventKind, TenantId, UsageEvent};

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        // Je Thread ein Ordner: die Tests laufen nebeneinander.
        let id = format!("{:?}", std::thread::current().id());
        let id = id.trim_matches(|c: char| !c.is_ascii_digit());
        let p = std::env::temp_dir().join(format!("ocdb-hotfuzz-{name}-{}-{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Dir(p)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn event() -> UsageEvent {
    UsageEvent {
        ts_ms: 1,
        event: EventKind::Recall,
        query_hash: Some("hash".into()),
        hit: Some(true),
        latency_us: Some(300),
        cost_tokens: None,
        lesson_row_id: Some(u64::MAX),
        injected_tokens: None,
        prevented_tokens: None,
        prevented_error: Some(false),
    }
}

fn sealed(body: &[u8]) -> Vec<u8> {
    let mut b = MAGIC.to_vec();
    b.extend((body.len() as u32).to_le_bytes());
    b.extend(crc32fast::hash(body).to_le_bytes());
    b.extend(body);
    b
}

/// Drei Rahmen, wie der Schreiber sie hinterlässt, und ein Rest vorab belegter Nullen.
fn seed() -> Vec<u8> {
    let v = codec::encode(&event()).unwrap();
    let mut b = Vec::new();
    for (tenant, key, seq, value) in [
        ("a", "eins", 1, Some(&v[..])),
        ("b", "zwei", 2, Some(&v[..])),
        ("a", "eins", 3, None),
    ] {
        let mut body = Vec::new();
        push(&mut body, tenant, key, seq, value);
        push(&mut body, tenant, "mehr", seq, value);
        b.extend(sealed(&body));
    }
    b.resize(b.len() + 64, 0);
    b
}

/// Rechnet die Prüfsummen neu, soweit die Längen in die Datei passen.
fn reseal(b: &mut [u8]) {
    let mut at = 0;
    while b.len() >= at + HEAD && b[at..at + HEAD].iter().any(|x| *x != 0) {
        let end = at + HEAD + u32_at(b, at + 4) as usize;
        let Some(body) = b.get(at + HEAD..end) else { return };
        let crc = crc32fast::hash(body).to_le_bytes();
        b[at..at + 4].copy_from_slice(&MAGIC);
        b[at + 8..at + HEAD].copy_from_slice(&crc);
        at = end;
    }
}

#[derive(Debug, Clone)]
enum Edit {
    Set(prop::sample::Index, u8),
    Flip(prop::sample::Index, u8),
    Cut(prop::sample::Index),
    Insert(prop::sample::Index, Vec<u8>),
    Remove(prop::sample::Index, usize),
}

fn edit() -> impl Strategy<Value = Edit> {
    let i = any::<prop::sample::Index>;
    prop_oneof![
        4 => (i(), any::<u8>()).prop_map(|(i, b)| Edit::Set(i, b)),
        2 => (i(), prop::sample::select(vec![0, 1, 127, 128, 255])).prop_map(|(i, b)| Edit::Set(i, b)),
        3 => (i(), 0..8u8).prop_map(|(i, b)| Edit::Flip(i, b)),
        1 => i().prop_map(Edit::Cut),
        1 => (i(), vec(any::<u8>(), 1..40)).prop_map(|(i, b)| Edit::Insert(i, b)),
        1 => (i(), 1..40usize).prop_map(|(i, n)| Edit::Remove(i, n)),
    ]
}

fn mutate(mut b: Vec<u8>, edits: &[Edit]) -> Vec<u8> {
    for e in edits {
        if b.is_empty() {
            break;
        }
        let n = b.len();
        match e {
            Edit::Set(i, v) => b[i.index(n)] = *v,
            Edit::Flip(i, bit) => b[i.index(n)] ^= 1 << bit,
            Edit::Cut(i) => b.truncate(i.index(n)),
            Edit::Insert(i, v) => {
                let at = i.index(n);
                b.splice(at..at, v.iter().copied());
            }
            Edit::Remove(i, len) => {
                let at = i.index(n);
                b.drain(at..(at + len).min(n));
            }
        }
    }
    b
}

fn read_bytes(b: &[u8]) -> Result<Vec<Op>> {
    let d = Dir::new("read");
    let path = d.0.join("1.wal");
    std::fs::write(&path, b).unwrap();
    read(&path)
}

/// Eine Änderung mit frei gewählten Feldern; die Längen passen zu ihr.
fn op() -> impl Strategy<Value = (String, String, u64, Option<Vec<u8>>)> {
    let good = Just(codec::encode(&event()).unwrap());
    let value = prop_oneof![
        3 => good.clone(),
        2 => (good, vec(edit(), 1..4)).prop_map(|(v, e)| mutate(v, &e)),
        1 => vec(any::<u8>(), 0..300),
    ];
    let seq = prop_oneof![0..20u64, any::<u64>(), Just(u64::MAX), Just(u64::MAX - 1)];
    (
        prop_oneof![6 => "[ab]", 1 => "\\PC{0,8}", 1 => Just("..".to_owned())],
        prop_oneof![4 => "[xy]", 1 => "\\PC{0,20}", 1 => Just(String::new())],
        seq,
        prop::option::weighted(0.8, value),
    )
}

/// Öffnet das Ziel zweimal und benutzt es. Was das Öffnen einmal annimmt, muss es auch danach annehmen:
/// beim ersten Mal ist das WAL schon nach Parquet umgeschrieben und gelöscht.
fn open_twice(name: &str, b: &[u8]) -> std::result::Result<(), TestCaseError> {
    let d = Dir::new("open");
    let dir = d.0.join(WAL_DIR);
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(dir.join(name), b).unwrap();
    let cfg = Config {
        max_wal_bytes: 1, // Vorab nur 64 KiB.
        ..Config::default()
    };
    let Ok(s) = HotStore::open(&d.0, cfg) else {
        return Ok(());
    };
    let a = TenantId::new("a").unwrap();
    let _ = (s.get(&a, "eins"), s.delete(&a, "x"), s.compact(&a));
    let wrote = s.put(&a, "neu", &event());
    if wrote.is_ok() {
        prop_assert_eq!(s.get(&a, "neu"), Some(event()));
    }
    drop(s);
    match HotStore::open(&d.0, cfg) {
        Ok(s) => prop_assert_eq!(s.get(&a, "neu"), wrote.is_ok().then(event)),
        Err(e) => prop_assert!(false, "angenommen, danach nicht mehr zu öffnen: {e}"),
    }
    Ok(())
}

fn cases(default: u32) -> ProptestConfig {
    // `with_cases` übergeht `PROPTEST_CASES`; hier soll die Variable gewinnen.
    let n = std::env::var("PROPTEST_CASES").ok().and_then(|v| v.parse().ok());
    ProptestConfig {
        failure_persistence: None,
        ..ProptestConfig::with_cases(n.unwrap_or(default))
    }
}

/// Sonst prüften die Tests vielleicht nur, dass alles abgelehnt wird.
#[test]
fn the_seed_is_valid_and_resealing_keeps_it() {
    let mut b = seed();
    reseal(&mut b);
    assert_eq!(b, seed());
    assert_eq!(read_bytes(&b).unwrap().len(), 6);
}

proptest! {
    #![proptest_config(cases(3000))]

    #[test]
    fn arbitrary_bytes_never_panic(mut b in vec(any::<u8>(), 0..600), seal in any::<bool>()) {
        if seal {
            reseal(&mut b);
        }
        let _ = read_bytes(&b);
    }

    #[test]
    fn mutated_logs_never_panic(edits in vec(edit(), 1..6), seal in any::<bool>()) {
        let mut b = mutate(seed(), &edits);
        if seal {
            reseal(&mut b);
        }
        let _ = read_bytes(&b);
    }

    /// Was sich dekodieren lässt, übersteht auch Kodieren und Dekodieren.
    #[test]
    fn mutated_rows_never_panic(edits in vec(edit(), 0..6), other in vec(any::<u8>(), 0..300)) {
        for b in [mutate(codec::encode(&event()).unwrap(), &edits), other] {
            if let Some(e) = codec::decode(&b) {
                let again = codec::encode(&e).and_then(|b| codec::decode(&b));
                prop_assert_eq!(again, Some(e));
            }
        }
    }
}

proptest! {
    // Jeder Fall öffnet zwei ganze Ziele mit fsync, darum weniger.
    #![proptest_config(cases(300))]

    #[test]
    fn a_mutated_log_that_opens_keeps_opening(
        edits in vec(edit(), 0..5),
        nr in prop::sample::select(vec![0, 1, u64::MAX - 1, u64::MAX]),
    ) {
        let mut b = mutate(seed(), &edits);
        reseal(&mut b);
        open_twice(&format!("{nr:020}.wal"), &b)?;
    }

    #[test]
    fn arbitrary_changes_that_open_keep_opening(ops in vec(op(), 1..6)) {
        let mut body = Vec::new();
        for (tenant, key, seq, value) in &ops {
            push(&mut body, tenant, key, *seq, value.as_deref());
        }
        open_twice("00000000000000000001.wal", &sealed(&body))?;
    }
}
