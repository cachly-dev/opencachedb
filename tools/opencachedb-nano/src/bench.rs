//! The benchmark the watch shows. Every phase is time-boxed, so one run takes well under a second plus, with flash,
//! the time to erase it.

use core::hint::black_box;

use crate::ben::{Ben, Candidate, MAX_CANDIDATES};
use crate::crc32c::crc32c;
use crate::db::{Db, DbError, DbMem, Op};
use crate::log::{Log, LogError, RamLog};
use crate::sketch::Sketch;
use crate::Workspace;

/// Rows in the index while it is measured, besides the 20 documents.
pub const ROWS: u32 = 2048;
const BOX_US: u64 = 100_000;
/// Ends a phase even if the clock stands still.
const MAX_ROUNDS: u32 = 4096;
const TENANT: u16 = 1;
const DOCS: u16 = 2;
const SEED: u32 = 0x6f43_4442;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Report {
    pub reads_per_s: u32,
    /// Commits of one row each.
    pub writes_per_s: u32,
    /// Mean time to rerank 20 candidates, reading them from the index included.
    pub rerank_us: u32,
    /// Mean time to learn from one feedback with 19 pairs.
    pub online_update_us: u32,
    /// Size of [`Workspace`]. The stack of the task comes on top.
    pub sram_bytes: u32,
    pub rows: u32,
    /// The CRC matches the published check value, and recovery after a torn write and after damage works.
    pub crc32c_ok: bool,
    /// Eight feedbacks moved the right document to the top.
    pub learned_ok: bool,
    /// Writes went to flash. Otherwise frames are built and copied, but nothing survives a reset.
    pub durable: bool,
}

/// Takes frames like flash would, but keeps only the last few KB. Reads as erased.
struct Discard<'a>(&'a mut [u8]);

impl Log for Discard<'_> {
    fn size(&self) -> u32 {
        512 * 1024
    }
    fn read(&mut self, _: u32, buf: &mut [u8]) -> Result<(), LogError> {
        buf.fill(0xff);
        Ok(())
    }
    fn write(&mut self, at: u32, data: &[u8]) -> Result<(), LogError> {
        let last = self.0.len().checked_sub(data.len()).ok_or(LogError)?;
        let at = at as usize % (last + 1);
        self.0[at..at + data.len()].copy_from_slice(data);
        black_box(&mut *self.0);
        Ok(())
    }
    fn erase(&mut self, _: u32, _: u32) -> Result<(), LogError> {
        Ok(())
    }
    fn sync(&mut self) -> Result<(), LogError> {
        Ok(())
    }
}

const QUERY: &str = "Why does the watch battery drain overnight?";
/// The text that helps says neither "drain" nor "overnight". Only feedback can bring it to the top.
const TARGET: usize = 12;
const TEXTS: [&str; MAX_CANDIDATES] = [
    "The watch battery is charged over USB-C.",
    "Battery drain test of the old watch, finished in March.",
    "Does the watch show the battery level?",
    "Overnight the watch shows only the time.",
    "The battery of the remote control is empty.",
    "Why the drain in the kitchen is blocked",
    "Anna bought a watch with a leather strap.",
    "The watch counts steps and heart rate.",
    "Overnight delivery costs 12 euros.",
    "Battery recycling is on Tuesday.",
    "The display of the watch has 502 lines.",
    "Watch the video about the battery.",
    "Always-on mode keeps the AMOLED lit; set the timeout to 10 s.",
    "Firmware 2.1 adds a new watch face.",
    "The alarm rings at 7.",
    "Bluetooth pairing needs the code 4711.",
    "The meeting about the budget moved to Friday.",
    "Why is the sky blue?",
    "The strap can be changed without tools.",
    "The weather in Berlin is fine.",
];

fn key(i: u32) -> [u8; 8] {
    let mut k = *b"r0000000";
    let mut n = i;
    for d in k[1..].iter_mut().rev() {
        *d = b'0' + (n % 10) as u8;
        n /= 10;
    }
    k
}

fn value(i: u32, version: u32) -> [u8; 24] {
    let mut v = *b"................payload.";
    v[..4].copy_from_slice(&i.to_le_bytes());
    v[4..8].copy_from_slice(&version.to_le_bytes());
    v
}

struct Random(u32);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
}

/// Runs `f` in rounds of `batch` until the time is up. Returns calls and microseconds.
fn timed(
    clock: &mut dyn FnMut() -> u64,
    batch: u32,
    mut f: impl FnMut() -> Result<(), DbError>,
) -> Result<(u32, u64), DbError> {
    let start = clock();
    let mut round = 0;
    loop {
        for _ in 0..batch {
            f()?;
        }
        round += 1;
        let us = clock().saturating_sub(start);
        if us >= BOX_US || round == MAX_ROUNDS {
            return Ok((round * batch, us));
        }
    }
}

fn per_second((n, us): (u32, u64)) -> u32 {
    (u64::from(n) * 1_000_000)
        .checked_div(us)
        .unwrap_or(0)
        .min(u32::MAX.into()) as u32
}

fn mean((n, us): (u32, u64)) -> u32 {
    us.div_ceil(u64::from(n)) as u32
}

/// Tears the last frame of a log in RAM and damages one in the middle. `true` if exactly the unconfirmed row is
/// missing in the first case and the second is reported.
pub fn recovery_drill(mem: &mut DbMem, ram: &mut [u8]) -> Result<bool, DbError> {
    const N: u32 = 40;
    let mut db = Db::format(mem, RamLog(ram), SEED)?;
    for i in 0..N {
        db.put(TENANT, &key(i), &value(i, 1))?;
    }
    let Some(last) = ram.iter().rposition(|b| *b != 0xff) else {
        return Ok(false);
    };
    ram[last - 8..=last].fill(0xff);
    let db = Db::open(mem, RamLog(ram), SEED)?;
    let kept = (0..N - 1).all(|i| db.get(TENANT, &key(i)) == Some(&value(i, 1)[..]));
    let torn = kept && db.len() == N as usize - 1;
    ram[last / 2] ^= 1;
    Ok(torn && Db::open(mem, RamLog(ram), SEED).err() == Some(DbError::Corrupt))
}

/// Runs everything once. `clock` returns microseconds. **`flash` is erased**; it needs at least 256 KB.
pub fn run(ws: &mut Workspace, clock: &mut dyn FnMut() -> u64, flash: Option<&mut dyn Log>) -> Result<Report, DbError> {
    let mut report = Report {
        sram_bytes: size_of::<Workspace>() as u32,
        crc32c_ok: crc32c(&[b"123456789"]) == 0xe306_9283 && recovery_drill(&mut ws.db, &mut ws.log)?,
        durable: flash.is_some(),
        ..Report::default()
    };
    let mut discard = Discard(&mut ws.log);
    let log: &mut dyn Log = match flash {
        Some(f) => f,
        None => &mut discard,
    };
    let mut db = Db::format(&mut ws.db, log, SEED)?;

    for from in (0..ROWS).step_by(16) {
        let rows: [_; 16] = core::array::from_fn(|i| (key(from + i as u32), value(from + i as u32, 0)));
        let ops = rows.each_ref().map(|(k, v)| Op {
            tenant: TENANT,
            key: k,
            value: Some(v),
        });
        db.commit(&ops)?;
    }
    // A document is stored with its sketch in front, so that reranking does not compute it again.
    let ben = &mut ws.ben;
    ben.clear();
    for (i, text) in TEXTS.iter().enumerate() {
        let mut row = [0u8; 128];
        let end = Sketch::BYTES + text.len();
        row[..Sketch::BYTES].copy_from_slice(&Sketch::new(text).to_bytes());
        row[Sketch::BYTES..end].copy_from_slice(text.as_bytes());
        db.put(DOCS, &[i as u8], &row[..end])?;
        ben.observe(text);
    }
    report.rows = db.len() as u32;

    let mut rng = Random(SEED);
    let reads = timed(clock, 64, || {
        let i = rng.next() % ROWS;
        let v = db.get(TENANT, &key(i)).ok_or(DbError::Corrupt)?;
        if v[..4] != i.to_le_bytes() {
            return Err(DbError::Corrupt);
        }
        Ok(())
    })?;
    report.reads_per_s = per_second(reads);
    let writes = timed(clock, 4, || {
        let i = rng.next();
        db.put(TENANT, &key(i % ROWS), &value(i % ROWS, i))
    })?;
    report.writes_per_s = per_second(writes);

    let pool = &mut ws.pool;
    let rerank = |ben: &Ben, pool: &mut _| {
        let blank = Candidate {
            text: "",
            base: 0.0,
            recency: 0.5,
            sketch: Sketch::default(),
        };
        let mut cands = [blank; MAX_CANDIDATES];
        for (i, c) in cands.iter_mut().enumerate() {
            let row = db.get(DOCS, &[i as u8]).ok_or(DbError::Corrupt)?;
            let (sketch, text) = row.split_at_checked(Sketch::BYTES).ok_or(DbError::Corrupt)?;
            c.sketch = Sketch::from_bytes(sketch).ok_or(DbError::Corrupt)?;
            c.text = core::str::from_utf8(text).map_err(|_| DbError::Corrupt)?;
            c.base = 10.0 - i as f32 * 0.4;
        }
        ben.rerank(QUERY, &cands, pool)
            .map(|order| black_box(order)[0] as usize)
            .map_err(|_| DbError::Invalid)
    };
    let shown: [usize; MAX_CANDIDATES] = core::array::from_fn(|i| i);
    let mut first = rerank(ben, pool)?;
    let cold = first;
    for _ in 0..8 {
        ben.update(pool, &[TARGET], &shown).map_err(|_| DbError::Invalid)?;
        first = rerank(ben, pool)?;
    }
    report.learned_ok = cold != TARGET && first == TARGET;

    report.rerank_us = mean(timed(clock, 1, || rerank(ben, pool).map(|_| ()))?);
    let update = timed(clock, 1, || {
        ben.update(pool, &[TARGET], &shown)
            .map(|_| ())
            .map_err(|_| DbError::Invalid)
    })?;
    report.online_update_us = mean(update);
    Ok(report)
}
