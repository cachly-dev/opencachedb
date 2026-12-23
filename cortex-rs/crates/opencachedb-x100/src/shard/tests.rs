use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;
use crate::io::Sim;

struct Dir(PathBuf);

impl Dir {
    fn new() -> Dir {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ocdb-x100-unit-{}-{n}", std::process::id()));
        fs::create_dir_all(&p).unwrap();
        Dir(p)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn small(shards: usize, backend: Backend) -> Config {
    Config {
        shards,
        backend,
        depth: 3,
        frame_bytes: 64 << 10,
        segment_bytes: 128 << 10,
        checkpoint_bytes: 512 << 10,
        ..Config::default()
    }
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as usize) % n
    }
}

type Map = BTreeMap<String, Vec<u8>>;

fn contents(s: &Shard) -> Map {
    let mut m = Map::new();
    s.each(|k, v| {
        assert!(m
            .insert(String::from_utf8(k.id.to_vec()).unwrap(), v.to_vec())
            .is_none());
    });
    m
}

fn change(m: &mut Map, id: &str, value: Option<&[u8]>) {
    match value {
        Some(v) => drop(m.insert(id.into(), v.to_vec())),
        None => drop(m.remove(id)),
    }
}

/// Alle Wege, jeweils über viele Segmente und Prüfpunkte: nach neuem Öffnen steht genau das Bestätigte da.
#[test]
fn every_backend_survives_segments_checkpoints_and_reopening() {
    for backend in [
        Backend::Auto,
        Backend::Uring { sqpoll: false },
        Backend::Uring { sqpoll: true },
        Backend::Direct,
    ] {
        if let (Backend::Uring { sqpoll }, p) = (backend, crate::probe()) {
            if (if sqpoll { p.sqpoll } else { p.uring }).is_err() {
                eprintln!("{backend:?} übersprungen: vom Kern verboten");
                continue;
            }
        }
        let (d, mut want, mut rng) = (Dir::new(), Map::new(), Rng(1));
        for round in 0..4 {
            let mut e = Engine::open(&d.0, small(1, backend)).unwrap();
            let s = &mut e.shards_mut()[0];
            assert_eq!(contents(s), want, "{backend:?}, Runde {round}");
            for _ in 0..30_000 {
                let id = format!("k{}", rng.below(3000));
                let value = (rng.below(8) > 0).then(|| vec![rng.below(256) as u8; rng.below(120)]);
                let key = Key::new("t", &id).unwrap();
                loop {
                    match s.put(key, value.as_deref()) {
                        Err(Error::Busy) => drop(s.poll().unwrap()),
                        r => {
                            r.unwrap();
                            break;
                        }
                    }
                }
                change(&mut want, &id, value.as_deref());
            }
            s.commit().unwrap();
            assert_eq!(contents(s), want);
            // Der Prüfpunkt kommt nur mit `poll` voran. In den ersten zwei Runden wird er fertig, danach bricht
            // ihn das Schließen womöglich ab.
            let t = std::time::Instant::now();
            while round < 2 && s.stats().checkpoints == 0 {
                s.poll().unwrap();
                assert!(t.elapsed().as_secs() < 30, "{:?}", s.stats());
            }
        }
    }
}

/// Sichtbar wird eine Änderung erst mit ihrer Bestätigung, und bestätigt wird der Reihe nach, auch wenn die Platte
/// den zweiten Rahmen zuerst fertig hat.
#[test]
fn nothing_is_visible_or_durable_before_all_earlier_frames_are() {
    let d = Dir::new();
    let mut e = Engine::open(&d.0, small(1, Backend::Direct)).unwrap();
    let s = &mut e.shards_mut()[0];
    s.io = Io::Sim(Sim::default());
    let (a, b) = (Key::new("t", "a").unwrap(), Key::new("t", "b").unwrap());
    let first = s.put(a, Some(b"1")).unwrap();
    s.poll().unwrap();
    let second = s.put(b, Some(b"2")).unwrap();
    s.poll().unwrap();
    assert!(first < second);
    let finish = |s: &mut Shard| {
        let Io::Sim(sim) = &mut s.io else { unreachable!() };
        let last = sim.writes.iter().filter(|w| !w.4).count() - 1;
        sim.finish(last);
        s.poll().unwrap();
    };
    finish(s);
    assert!(!s.is_durable(first) && !s.is_durable(second));
    assert_eq!((s.get(a), s.get(b)), (None, None));
    finish(s);
    assert!(s.is_durable(first) && s.is_durable(second));
    assert_eq!((s.get(a), s.get(b)), (Some(&b"1"[..]), Some(&b"2"[..])));
}

/// Stromausfall als Modell: Was bestätigt ist, steht auf der Platte. Von allem, was noch unterwegs war, überlebt je
/// Sektor von 512 Byte ein Zufall, in jeder Reihenfolge. Danach muss der Stand ein Anfang der Schreibfolge sein, der
/// alles Bestätigte enthält.
#[test]
fn power_loss_with_reordered_and_torn_writes_keeps_every_confirmed_change() {
    let (mut lost_frames, mut torn_beyond) = (0, 0);
    for seed in 0..600 {
        let mut rng = Rng(seed * 7919 + 1);
        let d = Dir::new();
        let mut cfg = small(1, Backend::Direct);
        cfg.checkpoint_bytes = u64::MAX; // Der Prüfpunkt läuft über echte Dateien; ihn prüft `tests/crash.rs`.
                                         // Kleine Segmente treffen den Wechsel, große mehr Lücken: vor jedem Wechsel ist nichts mehr unterwegs.
        cfg.segment_bytes <<= seed % 2 * 5;
        let mut e = Engine::open(&d.0, cfg).unwrap();
        let s = &mut e.shards_mut()[0];
        s.io = Io::Sim(Sim::default());
        // Alle Stände, nach jeder Änderung einer, und die Nummer ihres Rahmens.
        let mut states = vec![(Lsn(0), Map::new())];
        for _ in 0..rng.below(400) {
            let id = format!("k{}", rng.below(40));
            let value = (rng.below(5) > 0).then(|| vec![rng.below(256) as u8; rng.below(3000)]);
            let key = Key::new("t", &id).unwrap();
            let lsn = loop {
                match s.put(key, value.as_deref()) {
                    Err(Error::Busy) => {
                        let Io::Sim(sim) = &mut s.io else { unreachable!() };
                        let open = sim.writes.iter().filter(|w| !w.4).count();
                        sim.finish(rng.below(open));
                        s.poll().unwrap();
                    }
                    r => break r.unwrap(),
                }
            };
            let mut m = states.last().unwrap().1.clone();
            change(&mut m, &id, value.as_deref());
            states.push((lsn, m));
            if rng.below(4) == 0 {
                s.poll().unwrap();
            }
        }
        let confirmed = states.iter().skip(1).filter(|(l, _)| s.is_durable(*l)).count();
        let Io::Sim(mut sim) = std::mem::replace(&mut s.io, Io::Sim(Sim::default())) else {
            unreachable!()
        };
        // Der Strom fällt aus, nachdem die Platte einen Rahmen fertig hat, aber bevor es jemand erfährt.
        let open = sim.writes.iter().filter(|w| !w.4).count();
        if open > 0 && rng.below(2) == 0 {
            sim.finish(rng.below(open));
        }
        s.flights.clear();
        drop(e);
        let dir = d.0.join("0000");
        for (file, at, bytes, _, done) in &sim.writes {
            let f = File::options().write(true).open(path(&dir, *file, "log")).unwrap();
            for (i, sector) in bytes.chunks(512).enumerate() {
                if *done || rng.below(3) > 0 {
                    f.write_all_at(sector, at + i as u64 * 512).unwrap();
                }
            }
        }
        let open = sim.writes.iter().filter(|w| !w.4).count();
        lost_frames += open;
        torn_beyond += usize::from(sim.writes.iter().skip_while(|w| w.4).any(|w| w.4));
        let mut e = Engine::open(&d.0, cfg).unwrap();
        let got = contents(&e.shards()[0]);
        let hit = states.iter().enumerate().skip(confirmed).any(|(_, (_, m))| *m == got);
        assert!(
            hit,
            "Lauf {seed}: {confirmed} von {} bestätigt, Stand passt zu keinem Anfang",
            states.len() - 1
        );
        // Und es geht weiter: die Reste hinter der Lücke dürfen beim nächsten Öffnen nicht wiederkommen.
        let s = &mut e.shards_mut()[0];
        s.put(Key::new("t", "neu").unwrap(), Some(b"x")).unwrap();
        s.commit().unwrap();
        let mut want = got;
        want.insert("neu".into(), b"x".to_vec());
        drop(e);
        assert_eq!(
            contents(&Engine::open(&d.0, cfg).unwrap().shards()[0]),
            want,
            "Lauf {seed}"
        );
    }
    // Ohne diese Fälle hätte der Test nichts geprüft.
    assert!(lost_frames > 600 && torn_beyond > 50, "{lost_frames} {torn_beyond}");
}

/// Ein Schaden an einem Rahmen, den ein späterer schon für bestätigt hielt, wird gemeldet statt abgeschnitten.
#[test]
fn damage_to_confirmed_frames_is_reported_and_changes_nothing() {
    let d = Dir::new();
    let cfg = small(1, Backend::Direct);
    let mut e = Engine::open(&d.0, cfg).unwrap();
    let s = &mut e.shards_mut()[0];
    for i in 0..60 {
        s.put(Key::new("t", &format!("k{i}")).unwrap(), Some(&[7; 3000]))
            .unwrap();
        s.commit().unwrap();
    }
    assert!(s.segment > 0, "der Test soll über eine Segmentgrenze gehen");
    drop(e);
    let first = path(&d.0.join("0000"), 0, "log");
    let whole = fs::read(&first).unwrap();
    for at in [100, BLOCK * 5 + 8, whole.len() - BLOCK - 2000] {
        let mut bad = whole.clone();
        bad[at] ^= 4;
        fs::write(&first, &bad).unwrap();
        assert!(matches!(Engine::open(&d.0, cfg), Err(Error::Corrupt(_))), "Stelle {at}");
        assert_eq!(fs::read(&first).unwrap(), bad);
    }
    fs::write(&first, &whole).unwrap();
    assert_eq!(Engine::open(&d.0, cfg).unwrap().shards()[0].stats().rows, 60);
    // Danach steht alles in einem Prüfpunkt. Auch dessen Schaden wird gemeldet.
    let ckp = list(&d.0.join("0000"))
        .unwrap()
        .into_iter()
        .find(|f| f.1 == Ext::Checkpoint)
        .unwrap()
        .2;
    let mut bad = fs::read(&ckp).unwrap();
    bad[BLOCK + 50] ^= 1;
    fs::write(&ckp, bad).unwrap();
    assert!(matches!(Engine::open(&d.0, cfg), Err(Error::Corrupt(_))));
}

#[test]
fn limits_are_refused_before_anything_is_written() {
    let d = Dir::new();
    let cfg = Config {
        max_index_bytes: 1 << 20,
        ..small(1, Backend::Direct)
    };
    let mut e = Engine::open(&d.0, cfg).unwrap();
    assert!(matches!(Engine::open(&d.0, cfg), Err(Error::Locked)));
    let s = &mut e.shards_mut()[0];
    let k = Key::new("t", "k").unwrap();
    assert!(matches!(s.put(k, Some(&vec![0; MAX_VALUE + 1])), Err(Error::Invalid)));
    let mut n = 0;
    let full = loop {
        match s.put(Key::new("t", &format!("k{n}")).unwrap(), Some(&[0; 1000])) {
            Ok(_) => n += 1,
            Err(Error::Busy) => drop(s.poll().unwrap()),
            Err(e) => break e,
        }
    };
    assert!(matches!(full, Error::Full) && n > 100, "{full:?} {n}");
    s.commit().unwrap();
    assert!(s.stats().index_bytes <= cfg.max_index_bytes);
    s.put(Key::new("t", "k0").unwrap(), None).expect("Löschen geht immer");
}
