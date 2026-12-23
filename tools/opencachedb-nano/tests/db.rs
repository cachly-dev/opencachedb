use opencachedb_nano::db::MAX_BATCH_BYTES;
use opencachedb_nano::index::{ARENA_BYTES, MAX_ROWS};
use opencachedb_nano::{Db, DbError, DbMem, Log, LogError, Op, RamLog};
use std::collections::BTreeMap;

fn mem() -> Box<DbMem> {
    Box::new(DbMem::new())
}

/// NOR flash that loses power after a number of steps. A step programs one byte or erases one sector.
#[derive(Clone)]
struct Flash {
    bytes: Vec<u8>,
    steps: usize,
    used: usize,
}

impl Flash {
    fn new(size: usize) -> Self {
        Flash {
            bytes: vec![0xff; size],
            steps: usize::MAX,
            used: 0,
        }
    }
    fn step(&mut self) -> Result<(), LogError> {
        if self.used == self.steps {
            return Err(LogError);
        }
        self.used += 1;
        Ok(())
    }
}

impl Log for Flash {
    fn size(&self) -> u32 {
        self.bytes.len() as u32
    }
    fn read(&mut self, at: u32, buf: &mut [u8]) -> Result<(), LogError> {
        buf.copy_from_slice(&self.bytes[at as usize..at as usize + buf.len()]);
        Ok(())
    }
    fn write(&mut self, at: u32, data: &[u8]) -> Result<(), LogError> {
        for (i, b) in data.iter().enumerate() {
            self.step()?;
            let cell = &mut self.bytes[at as usize + i];
            assert_eq!(*cell, 0xff, "write to a place that is not erased");
            *cell = *b;
        }
        Ok(())
    }
    fn erase(&mut self, at: u32, len: u32) -> Result<(), LogError> {
        assert!(at.is_multiple_of(4096) && len.is_multiple_of(4096));
        for from in (at as usize..(at + len) as usize).step_by(4096) {
            let powered = self.step();
            let sector = &mut self.bytes[from..from + 4096];
            if powered.is_err() {
                // An interrupted erase leaves anything behind.
                sector.iter_mut().step_by(3).for_each(|b| *b = 0xff);
                return Err(LogError);
            }
            sector.fill(0xff);
        }
        Ok(())
    }
    fn sync(&mut self) -> Result<(), LogError> {
        Ok(())
    }
}

struct Rng(u32);

impl Rng {
    fn below(&mut self, n: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 % n
    }
}

type Model = BTreeMap<(u16, Vec<u8>), Vec<u8>>;

fn same<L: Log>(db: &Db<'_, L>, model: &Model) -> bool {
    db.len() == model.len() && model.iter().all(|((t, k), v)| db.get(*t, k) == Some(&v[..]))
}

type Change = (u16, Vec<u8>, Option<Vec<u8>>);

/// Commits of 1 to 3 changes on few keys, so that rows are replaced, deleted and written again.
fn commits(n: usize, longest: u32) -> Vec<Vec<Change>> {
    let mut r = Rng(7);
    let change = |r: &mut Rng| {
        let key = format!("k{}", r.below(12)).into_bytes();
        let value = (r.below(4) > 0).then(|| (0..r.below(longest)).map(|_| r.below(256) as u8).collect());
        (r.below(2) as u16, key, value)
    };
    (0..n)
        .map(|_| (0..=r.below(3)).map(|_| change(&mut r)).collect())
        .collect()
}

fn ops(c: &[Change]) -> Vec<Op<'_>> {
    c.iter()
        .map(|(tenant, key, value)| Op {
            tenant: *tenant,
            key,
            value: value.as_deref(),
        })
        .collect()
}

fn apply(model: &mut Model, c: &[Change]) {
    for (t, k, v) in c {
        match v {
            Some(v) => model.insert((*t, k.clone()), v.clone()),
            None => model.remove(&(*t, k.clone())),
        };
    }
}

/// Cuts the power after every single step of a run that includes several checkpoints. After each cut the store must
/// open with exactly the confirmed commits, or with one more if its frame was already complete, and accept writes.
#[test]
fn a_power_cut_at_any_byte_loses_no_confirmed_commit() {
    let work = &commits(330, 40)[..];
    let mut m = mem();
    let mut full = Flash::new(8192);
    let mut db = Db::open(&mut m, &mut full, 1).unwrap();
    work.iter().for_each(|c| db.commit(&ops(c)).unwrap());
    let total = full.used;
    assert!(total > 5 * 4096, "too short for several checkpoints: {total}");

    let (torn, whole) = std::thread::scope(|s| {
        let part = |i| s.spawn(move || cut_at((i..total).step_by(4), work));
        let parts = [0, 1, 2, 3].map(part);
        parts.into_iter().fold((0, 0), |sum, p| {
            let (t, w) = p.join().unwrap();
            (sum.0 + t, sum.1 + w)
        })
    });
    assert!(torn > 1000 && whole > 0, "{torn} {whole}");
}

/// Returns how often the cut commit was gone and how often it was there.
fn cut_at(cuts: impl Iterator<Item = usize>, work: &[Vec<Change>]) -> (u32, u32) {
    let mut m = mem();
    let (mut torn, mut whole) = (0, 0);
    for steps in cuts {
        let mut flash = Flash::new(8192);
        flash.steps = steps;
        let mut confirmed = Model::new();
        let mut next = Model::new();
        if let Ok(mut db) = Db::open(&mut m, &mut flash, 1) {
            for c in work {
                next = confirmed.clone();
                apply(&mut next, c);
                if db.commit(&ops(c)).is_err() {
                    // After an error nothing is accepted, and the old state stays readable.
                    assert_eq!(db.put(1, b"x", b"y"), Err(DbError::Log));
                    assert!(same(&db, &confirmed));
                    break;
                }
                confirmed = next.clone();
            }
        }
        flash.steps = usize::MAX;
        let mut db = match Db::open(&mut m, &mut flash, 2) {
            Ok(db) => db,
            // The very first header was cut off: nothing had been confirmed.
            Err(DbError::Unformatted) if steps < 16 => continue,
            Err(e) => panic!("{steps}: {e:?}"),
        };
        if same(&db, &confirmed) {
            torn += 1;
        } else {
            assert!(
                same(&db, &next),
                "{steps}: neither the state before nor after the cut commit"
            );
            confirmed = next;
            whole += 1;
        }
        db.put(9, b"after", b"cut").unwrap();
        confirmed.insert((9, b"after".to_vec()), b"cut".to_vec());
        assert!(same(&Db::open(&mut m, &mut flash, 3).unwrap(), &confirmed), "{steps}");
    }
    (torn, whole)
}

#[test]
fn damage_before_the_last_frame_is_reported() {
    let mut m = mem();
    let mut flash = Flash::new(8192);
    let mut db = Db::open(&mut m, &mut flash, 1).unwrap();
    for i in 0..5u8 {
        db.put(1, &[i], &[i; 20]).unwrap();
    }
    let frame = 16 + 5 + 1 + 20 + 2;
    // Every bit of the segment header and the first four frames.
    for at in 0..16 + 4 * frame {
        for bit in 0..8 {
            let mut bad = flash.clone();
            bad.bytes[at] ^= 1 << bit;
            let padding = at >= 16 && (at - 16) % frame >= frame - 2;
            match Db::open(&mut m, &mut bad, 1) {
                Ok(db) => assert!(padding && db.len() == 5, "{at}.{bit} went unnoticed"),
                Err(e) => assert!(!padding && e == DbError::Corrupt, "{at}.{bit}: {e:?}"),
            };
        }
    }
}

/// A snapshot was complete before its header was written. Damage to its end is never a torn write.
#[test]
fn a_damaged_snapshot_is_reported_even_at_its_end() {
    let mut m = mem();
    let mut flash = Flash::new(8192);
    let mut db = Db::open(&mut m, &mut flash, 1).unwrap();
    for i in 0..15u8 {
        db.put(1, &[i], &[i; 200]).unwrap();
    }
    for _ in 0..4 {
        db.put(1, &[0], &[7; 200]).unwrap();
    }
    assert_eq!(&flash.bytes[4096..4100], b"oNS1", "no checkpoint happened");
    let end = u32::from_le_bytes(flash.bytes[4104..4108].try_into().unwrap()) as usize;
    // Without the commits after the snapshot, its last frame is the last of the segment.
    flash.bytes[4096 + end..].fill(0xff);
    assert_eq!(Db::open(&mut m, &mut flash, 1).unwrap().len(), 15);
    flash.bytes[4096 + end - 10] ^= 1;
    assert_eq!(Db::open(&mut m, &mut flash, 1).err(), Some(DbError::Corrupt));
}

#[test]
fn a_foreign_log_is_not_overwritten() {
    let mut m = mem();
    let mut flash = Flash::new(8192);
    flash.bytes[5000..5010].copy_from_slice(b"other data");
    let before = flash.bytes.clone();
    assert_eq!(Db::open(&mut m, &mut flash, 1).err(), Some(DbError::Unformatted));
    assert_eq!(flash.bytes, before);
    Db::format(&mut m, &mut flash, 1).unwrap().put(1, b"a", b"b").unwrap();
    assert_eq!(Db::open(&mut m, &mut flash, 1).unwrap().get(1, b"a"), Some(&b"b"[..]));
    assert_eq!(Db::open(&mut m, Flash::new(4096), 1).err(), Some(DbError::LogFull));
}

#[test]
fn behaves_like_a_map() {
    let mut m = mem();
    let mut ram = vec![0xff; 512 * 1024];
    let mut db = Db::open(&mut m, RamLog(&mut ram), 5).unwrap();
    let mut model = Model::new();
    let mut r = Rng(3);
    for n in 0..60_000 {
        let (t, k) = (r.below(3) as u16, format!("key-{}", r.below(900)).into_bytes());
        if r.below(5) == 0 {
            db.delete(t, &k).unwrap();
            model.remove(&(t, k));
        } else {
            let v = vec![n as u8; r.below(60) as usize];
            match db.put(t, &k, &v) {
                Ok(()) => drop(model.insert((t, k), v)),
                Err(e) => {
                    // Nothing changed, neither here nor in the log.
                    assert_eq!(e, DbError::IndexFull);
                    assert_eq!(db.get(t, &k), model.get(&(t, k)).map(|v| &v[..]));
                }
            }
        }
        if n % 5000 == 0 {
            assert!(same(&db, &model), "{n}");
        }
    }
    assert!(same(&db, &model) && model.len() > 1500);
    assert!(same(&Db::open(&mut m, RamLog(&mut ram), 6).unwrap(), &model));
}

#[test]
fn holds_more_than_2000_rows_and_refuses_the_first_that_does_not_fit() {
    for (value, least) in [(24, 2400), (1, MAX_ROWS)] {
        let mut m = mem();
        let mut ram = vec![0xff; 512 * 1024];
        let mut db = Db::open(&mut m, RamLog(&mut ram), 5).unwrap();
        let mut n = 0u32;
        while db.put(1, format!("r{n:07}").as_bytes(), &vec![b'v'; value]).is_ok() {
            n += 1;
        }
        assert!(n as usize >= least, "{n} rows of {value} bytes");
        assert!(n as usize == MAX_ROWS || (n as usize + 1) * (4 + 8 + value) > ARENA_BYTES);
        assert_eq!(db.put(1, b"r9999999", &vec![b'v'; value]), Err(DbError::IndexFull));
        // A full store still replaces and deletes, and then has room again.
        db.put(1, b"r0000000", &vec![b'w'; value]).unwrap();
        db.delete(1, b"r0000001").unwrap();
        db.put(1, b"r9999999", &vec![b'v'; value]).unwrap();
        assert_eq!(db.len(), n as usize);
        assert_eq!(Db::open(&mut m, RamLog(&mut ram), 9).unwrap().len(), n as usize);
    }
}

/// If the live rows do not fit into half of the log, the store says so and keeps what it has.
#[test]
fn a_log_that_is_too_small_refuses_before_erasing() {
    let mut m = mem();
    let mut flash = Flash::new(8192);
    let mut db = Db::open(&mut m, &mut flash, 1).unwrap();
    let mut n = 0u8;
    let error = loop {
        match db.put(1, &[n], &[n; 100]) {
            Ok(()) => n += 1,
            Err(e) => break e,
        }
    };
    assert_eq!(error, DbError::LogFull);
    assert_eq!(db.len(), n as usize);
    assert_eq!(Db::open(&mut m, &mut flash, 1).unwrap().len(), n as usize);
}

#[test]
fn tenants_are_separate_and_bad_input_is_refused() {
    let mut m = mem();
    let mut ram = vec![0xff; 8192];
    let mut db = Db::open(&mut m, RamLog(&mut ram), 1).unwrap();
    db.put(1, b"k", b"one").unwrap();
    db.put(2, b"k", b"two").unwrap();
    db.delete(2, b"k").unwrap();
    assert_eq!(
        (db.get(1, b"k"), db.get(2, b"k"), db.get(3, b"k")),
        (Some(&b"one"[..]), None, None)
    );
    assert_eq!(db.put(1, b"", b"v"), Err(DbError::Invalid));
    assert_eq!(db.put(1, &[1; 256], b"v"), Err(DbError::Invalid));
    assert_eq!(db.put(1, b"k", &[1; 256]), Err(DbError::Invalid));
    db.put(1, &[1; 255], &[2; 255]).unwrap();
    let op = Op {
        tenant: 1,
        key: b"abc",
        value: Some(&[0; 200]),
    };
    const { assert!(6 * 208 > MAX_BATCH_BYTES) };
    assert_eq!(db.commit(&[op; 6]), Err(DbError::Invalid));
    db.commit(&[]).unwrap();
    assert_eq!(db.len(), 2);
}

#[test]
fn random_bytes_never_panic() {
    let mut r = Rng(11);
    let mut m = mem();
    let mut flash = Flash::new(8192);
    let mut db = Db::open(&mut m, &mut flash, 1).unwrap();
    commits(60, 40).iter().for_each(|c| db.commit(&ops(c)).unwrap());
    for _ in 0..3000 {
        let mut bad = flash.clone();
        for _ in 0..=r.below(20) {
            let at = r.below(4096) as usize;
            bad.bytes[at] = r.below(256) as u8;
        }
        let _ = Db::open(&mut m, &mut bad, 1);
    }
}
