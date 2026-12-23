//! Property-Tests des WAL-Lesers: beliebige und verstümmelte Bytes enden in Zeilen oder einem Fehler, nie in Panik.
//!
//! Mit Prüfsummen kommt fast keine Verstümmelung an ihnen vorbei. Darum rechnet [`reseal`] sie danach neu: so
//! sieht der Leser dahinter dieselben Bytes wie bei jemandem, der den Datenordner beschreiben darf.
//!
//! Mehr Fälle: `PROPTEST_CASES=100000 cargo test --release -p opencachedb-ingest fuzz`.

use std::sync::LazyLock;

use proptest::collection::vec;
use proptest::prelude::*;

use super::*;
use crate::table;
use crate::{Config, EventKind, Filter, Ingestor, UsageEvent};

const NR: u64 = 1;

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let p = std::env::temp_dir().join(format!("ocdb-fuzz-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Dir(p)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn frame(tenant: &str, rows: i64) -> Frame {
    let body = columns::encode(&batch(rows)).unwrap();
    Frame::new(Kind::Rows, tenant, rows as usize, body)
}

fn batch(rows: i64) -> RecordBatch {
    let events: Vec<UsageEvent> = (0..rows)
        .map(|i| UsageEvent {
            ts_ms: i,
            event: EventKind::Query,
            query_hash: (i % 2 == 0).then(|| format!("hash-{i}")),
            hit: Some(i % 3 == 0),
            latency_us: Some(i as u64),
            cost_tokens: None,
            lesson_row_id: Some(7),
            injected_tokens: None,
            prevented_tokens: None,
            prevented_error: None,
        })
        .collect();
    table::batch(&events).unwrap()
}

/// Ein abgeschlossenes, ein offenes Segment und die Marke dazu.
struct Seed {
    ended: Vec<u8>,
    open: Vec<u8>,
    mark: Vec<u8>,
    /// Offen, aus der Fassung davor (Arrow-IPC).
    v2: Vec<u8>,
}

impl Seed {
    fn pick(&self, which: usize) -> Vec<u8> {
        [&self.ended, &self.open, &self.v2][which].clone()
    }
}

static SEED: LazyLock<Seed> = LazyLock::new(|| {
    let d = Dir::new("seed");
    let (mut wal, ..) = Wal::open(&d.0, lock(&d.0).unwrap(), 4096, 0).unwrap();
    let dir = d.0.join(WAL_DIR);
    let mut frames = [
        frame("a", 3),
        Frame::new(Kind::Erase, "a", 0, Vec::new()),
        frame("mandant-b", 9),
    ];
    wal.commit(&mut frames, &|_| false).unwrap();
    let (at, mark) = (wal.pos as usize, fs::read(dir.join("durable")).unwrap());
    let mut open = fs::read(segment_path(&dir, NR)).unwrap();
    // Ein Rest der vorab belegten Nullen genügt; ganz gelesen kostet er nur Zeit.
    open.truncate(at + 64);
    wal.rotate(allocate(&dir, "x.spare", 4096).unwrap(), &|_| false)
        .unwrap();
    let mut ended = fs::read(segment_path(&dir, NR)).unwrap();
    ended.truncate(at + HEAD);
    let mut v2 = tests::arrow_segment(
        SEGMENT_MAGIC_V2,
        Sum::Crc32c,
        NR,
        &[("a", batch(3)), ("a", batch(1)), ("mandant-b", batch(9))],
    );
    v2.resize(v2.len() + 64, 0);
    Seed { ended, open, mark, v2 }
});

#[derive(Debug, Clone)]
enum Edit {
    Set(prop::sample::Index, u8),
    Flip(prop::sample::Index, u8),
    /// Vier Bytes auf einmal: Längen, Zeilenzahlen, Verweise im Flatbuffer.
    Word(prop::sample::Index, u32),
    Cut(prop::sample::Index),
    Insert(prop::sample::Index, Vec<u8>),
    Remove(prop::sample::Index, usize),
}

fn edit() -> impl Strategy<Value = Edit> {
    let i = any::<prop::sample::Index>;
    let word = prop_oneof![
        any::<u32>(),
        prop::sample::select(vec![0, 1, 7, 8, 0x7fff_ffff, 0x8000_0000, 0xffff_fff8, u32::MAX]),
    ];
    prop_oneof![
        3 => (i(), any::<u8>()).prop_map(|(i, b)| Edit::Set(i, b)),
        3 => (i(), 0..8u8).prop_map(|(i, b)| Edit::Flip(i, b)),
        4 => (i(), word).prop_map(|(i, w)| Edit::Word(i, w)),
        1 => i().prop_map(Edit::Cut),
        1 => (i(), vec(any::<u8>(), 1..40)).prop_map(|(i, b)| Edit::Insert(i, b)),
        1 => (i(), 1..40usize).prop_map(|(i, n)| Edit::Remove(i, n)),
    ]
}

fn apply(b: &mut Vec<u8>, edits: &[Edit]) {
    for e in edits {
        if b.is_empty() {
            return;
        }
        let n = b.len();
        match e {
            Edit::Set(i, v) => b[i.index(n)] = *v,
            Edit::Flip(i, bit) => b[i.index(n)] ^= 1 << bit,
            Edit::Word(i, w) => {
                // Felder liegen auf vier Byte ausgerichtet.
                let at = i.index(n) & !3;
                let end = (at + 4).min(n);
                b[at..end].copy_from_slice(&w.to_le_bytes()[..end - at]);
            }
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
}

/// Macht Kennung, Nummer und alle Prüfsummen wieder gültig, soweit die Längen in die Datei passen.
fn reseal(b: &mut [u8], nr: u64) {
    let put = |b: &mut [u8], at: usize, v: u32| b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    let sum = Sum::Crc32c;
    if b.len() < 24 {
        return;
    }
    if b[..8] != *SEGMENT_MAGIC_V2 {
        b[..8].copy_from_slice(SEGMENT_MAGIC);
    }
    b[8..16].copy_from_slice(&nr.to_le_bytes());
    let end = 24 + u32_at(b, 16) as usize;
    let Some(schema) = b.get(24..end) else { return };
    let crc = sum.add(sum.of(&b[8..20]), schema);
    put(b, 20, crc);
    let mut at = end.next_multiple_of(64);
    while b.len() >= at + HEAD && b[at..at + HEAD].iter().any(|x| *x != 0) {
        let name = usize::from(u16::from_le_bytes([b[at + 24], b[at + 25]])).next_multiple_of(8);
        let end = at + HEAD + name + u32_at(b, at + 16) as usize;
        let Some(rest) = b.get(at + HEAD..end) else { return };
        let crc = sum.of(rest);
        put(b, at, FRAME_MAGIC);
        b[at + 8..at + 16].copy_from_slice(&nr.to_le_bytes());
        put(b, at + 28, crc);
        let crc = sum.of(&b[at + 8..at + HEAD]);
        put(b, at + 4, crc);
        at = end;
    }
}

fn read_segment(b: &[u8]) -> Result<Segment> {
    // Je Thread eine Datei: die Tests laufen nebeneinander.
    let id = format!("{:?}", std::thread::current().id());
    let d = Dir::new(&format!("seg-{}", id.trim_matches(|c: char| !c.is_ascii_digit())));
    let path = d.0.join("s.wal");
    fs::write(&path, b).unwrap();
    replay(&path, NR)
}

fn check(b: &[u8]) -> std::result::Result<(), TestCaseError> {
    if let Ok(s) = read_segment(b) {
        for r in &s.frames {
            prop_assert!(r.batch.schema().fields() == SCHEMA.fields());
        }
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
fn seeds_are_valid_and_resealing_keeps_them() {
    for (seed, ended) in [(&SEED.ended, true), (&SEED.open, false), (&SEED.v2, false)] {
        let mut b = seed.clone();
        reseal(&mut b, NR);
        assert_eq!(&b, seed);
        let s = read_segment(&b).unwrap();
        assert_eq!((s.frames.len(), s.ended, s.torn), (3, ended, false));
    }
}

proptest! {
    #![proptest_config(cases(3000))]

    #[test]
    fn arbitrary_bytes_never_panic(mut b in vec(any::<u8>(), 0..600), seal in any::<bool>()) {
        if seal {
            reseal(&mut b, NR);
        }
        check(&b)?;
    }

    #[test]
    fn mutated_segments_never_panic(edits in vec(edit(), 1..6), which in 0..3usize) {
        let mut b = SEED.pick(which);
        apply(&mut b, &edits);
        check(&b)?;
    }

    #[test]
    fn mutated_segments_with_valid_checksums_never_panic(edits in vec(edit(), 1..6), which in 0..3usize) {
        let mut b = SEED.pick(which);
        apply(&mut b, &edits);
        reseal(&mut b, NR);
        check(&b)?;
    }
}

proptest! {
    // Jeder Fall öffnet ein ganzes Ziel mit Threads und fsync, darum weniger.
    #![proptest_config(cases(300))]

    /// Der ganze Weg: öffnen, alles nach Parquet schreiben, lesen, noch einmal öffnen.
    #[test]
    fn opening_a_mutated_log_never_panics(
        edits in vec(edit(), 0..4),
        mark in vec(edit(), 0..2),
        nr in prop::sample::select(vec![0, NR, u64::MAX - 1, u64::MAX]),
        seal in any::<bool>(),
    ) {
        let d = Dir::new("open");
        let dir = d.0.join(WAL_DIR);
        fs::create_dir(&dir).unwrap();
        let (mut b, mut m) = (SEED.open.clone(), SEED.mark.clone());
        apply(&mut b, &edits);
        m[..8].copy_from_slice(&nr.to_le_bytes());
        apply(&mut m, &mark);
        if seal {
            reseal(&mut b, nr);
            if m.len() == 20 {
                let crc = Sum::Crc32c.of(&m[..16]);
                m[16..].copy_from_slice(&crc.to_le_bytes());
            }
        }
        fs::write(segment_path(&dir, nr), &b).unwrap();
        fs::write(dir.join("durable"), &m).unwrap();
        let all = Filter {
            ts_ms: i64::MIN..i64::MAX,
            at_least: None,
        };
        for _ in 0..2 {
            let Ok(ing) = Ingestor::open(&d.0, Config::default()) else { break };
            let flushed = ing.flush();
            // `WorkerLost` hieße, dass ein Hintergrund-Thread gestorben ist.
            prop_assert!(!matches!(flushed, Err(IngestError::WorkerLost)), "{:?}", ing.background_error());
            for t in ["a", "mandant-b"] {
                let _ = ing.scan(&TenantId::new(t).unwrap(), &all);
            }
        }
    }
}
