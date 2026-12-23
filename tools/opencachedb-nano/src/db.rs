//! Rows by `(tenant, key)`, kept in RAM and written to a log first.
//!
//! ```text
//! log     = segment | segment                       each a multiple of 4096 bytes
//! segment = "oNS1" | epoch u32 | end of snapshot u32 | CRC32C u32 | frame* | erased bytes
//! frame   = "oNW1" | body length u16 | kind u8 | 0 | epoch u32 | CRC32C u32 | change* | padding to 4 bytes
//! change  = tenant u16 | key length u8 | value length u8 | 1 = set, 0 = delete | key | value
//! ```
//!
//! **Commit.** One frame per [`Db::commit`]. The change is durable before it becomes visible, and a frame counts as a
//! whole or not at all. A commit that returned `Ok` survives a power cut.
//!
//! **Checkpoint.** When a segment is full, the live rows go to the other one under the next epoch. Its header is
//! written last: until then the old segment counts. The header also says how far the snapshot reaches, so a damaged
//! snapshot is never taken for a torn end.
//!
//! **Damage.** Only the last frame can be torn, and nobody got a confirmation for it. An intact frame behind a damaged
//! one means that the log is corrupt; [`Db::open`] reports that instead of dropping rows. Limit: damage to the very
//! last frame looks like a torn one.

use crate::crc32c::crc32c;
use crate::index::{Index, MAX_LEN};
use crate::log::{Log, LogError, SECTOR};

const SEGMENT: [u8; 4] = *b"oNS1";
const FRAME: [u8; 4] = *b"oNW1";
const HEAD: usize = 16;
const FRAME_MAX: usize = 1024;
/// Most bytes the changes of one commit may take, at 5 + key + value each.
pub const MAX_BATCH_BYTES: usize = FRAME_MAX - HEAD;
const OP_HEAD: usize = 5;

const COMMIT: u8 = 0;
const SNAPSHOT: u8 = 1;

/// One change. `value = None` deletes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Op<'a> {
    pub tenant: u16,
    pub key: &'a [u8],
    pub value: Option<&'a [u8]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DbError {
    /// Key empty or longer than 255 bytes, value longer than 255 bytes, or batch over [`MAX_BATCH_BYTES`].
    Invalid,
    /// No room in RAM. Nothing was written. Nothing is evicted: a missing row always means "does not exist".
    IndexFull,
    /// The live rows do not fit into half of the log. Nothing was written.
    LogFull,
    /// The medium failed, now or earlier. Whether the last change is stored is unknown. Open again.
    Log,
    /// The log holds something else. [`Db::format`] erases it.
    Unformatted,
    /// An intact frame follows a damaged one.
    Corrupt,
}

impl From<LogError> for DbError {
    fn from(_: LogError) -> Self {
        DbError::Log
    }
}

/// The RAM of a [`Db`].
pub struct DbMem {
    index: Index,
    buf: [u8; FRAME_MAX],
}

impl DbMem {
    pub const fn new() -> Self {
        Self {
            index: Index::new(),
            buf: [0; FRAME_MAX],
        }
    }
}

impl Default for DbMem {
    fn default() -> Self {
        Self::new()
    }
}

pub struct Db<'a, L: Log> {
    mem: &'a mut DbMem,
    log: L,
    segment_len: u32,
    /// 0 or 1.
    active: u32,
    epoch: u32,
    /// Where the next frame goes, within the segment.
    at: u32,
    /// Bytes behind `at` are not erased: the next write needs a fresh segment.
    dirty: bool,
    failed: bool,
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn padded(body: usize) -> u32 {
    ((HEAD + body + 3) & !3) as u32
}

fn op_bytes(op: &Op<'_>) -> usize {
    OP_HEAD + op.key.len() + op.value.map_or(0, <[u8]>::len)
}

/// Writes the change into `buf[*at..]`. The caller has checked the space.
fn put_op(buf: &mut [u8], at: &mut usize, op: &Op<'_>) {
    let value = op.value.unwrap_or_default();
    let [a, b] = op.tenant.to_le_bytes();
    let head = [a, b, op.key.len() as u8, value.len() as u8, op.value.is_some() as u8];
    for part in [&head[..], op.key, value] {
        buf[*at..*at + part.len()].copy_from_slice(part);
        *at += part.len();
    }
}

fn take_op<'b>(b: &mut &'b [u8]) -> Option<Op<'b>> {
    let (head, rest) = b.split_at_checked(OP_HEAD)?;
    let (key, rest) = rest.split_at_checked(head[2].into())?;
    let (value, rest) = rest.split_at_checked(head[3].into())?;
    *b = rest;
    (!key.is_empty() && head[4] <= 1).then_some(Op {
        tenant: u16::from_le_bytes([head[0], head[1]]),
        key,
        value: (head[4] == 1).then_some(value),
    })
}

/// Completes the frame whose body is `buf[HEAD..end]` and returns its length with padding.
fn seal(buf: &mut [u8; FRAME_MAX], end: usize, kind: u8, epoch: u32) -> usize {
    let total = padded(end - HEAD) as usize;
    buf[end..total].fill(0);
    buf[..4].copy_from_slice(&FRAME);
    buf[4..6].copy_from_slice(&((end - HEAD) as u16).to_le_bytes());
    buf[6..8].copy_from_slice(&[kind, 0]);
    buf[8..12].copy_from_slice(&epoch.to_le_bytes());
    let crc = crc32c(&[&buf[..12], &buf[HEAD..end]]);
    buf[12..HEAD].copy_from_slice(&crc.to_le_bytes());
    total
}

struct Frame {
    body: usize,
    kind: u8,
    epoch: u32,
}

/// Reads the frame at `at` into `buf` if it is whole and ends before `end`.
fn read_frame(log: &mut impl Log, buf: &mut [u8; FRAME_MAX], at: u32, end: u32) -> Result<Option<Frame>, LogError> {
    if end.saturating_sub(at) < HEAD as u32 {
        return Ok(None);
    }
    log.read(at, &mut buf[..HEAD])?;
    let body = u16::from_le_bytes([buf[4], buf[5]]) as usize;
    if buf[..4] != FRAME || body > MAX_BATCH_BYTES || padded(body) > end - at {
        return Ok(None);
    }
    log.read(at + HEAD as u32, &mut buf[HEAD..HEAD + body])?;
    let whole = crc32c(&[&buf[..12], &buf[HEAD..HEAD + body]]) == u32_at(buf, 12);
    Ok(whole.then_some(Frame {
        body,
        kind: buf[6],
        epoch: u32_at(buf, 8),
    }))
}

struct Scan {
    /// Highest epoch of an intact commit frame, 0 if there is none.
    commit: u32,
    /// Any intact frame.
    any: bool,
    blank: bool,
}

/// Searches every place where a frame could start.
fn scan(log: &mut impl Log, buf: &mut [u8; FRAME_MAX], from: u32, end: u32) -> Result<Scan, LogError> {
    let mut found = Scan {
        commit: 0,
        any: false,
        blank: true,
    };
    let mut chunk = [0u8; 256];
    let mut at = from;
    while at < end {
        let n = (end - at).min(chunk.len() as u32);
        let part = &mut chunk[..n as usize];
        log.read(at, part)?;
        found.blank &= part.iter().all(|b| *b == 0xff);
        for (i, w) in part.chunks_exact(4).enumerate() {
            if w == FRAME {
                if let Some(f) = read_frame(log, buf, at + i as u32 * 4, end)? {
                    found.any = true;
                    if f.kind == COMMIT {
                        found.commit = found.commit.max(f.epoch);
                    }
                }
            }
        }
        at += n;
    }
    Ok(found)
}

/// Epoch and end of the snapshot. Both 0 if the header is not intact.
fn segment_head(log: &mut impl Log, at: u32) -> Result<(u32, u32), LogError> {
    let mut h = [0u8; HEAD];
    log.read(at, &mut h)?;
    let whole = h[..4] == SEGMENT && crc32c(&[&h[..12]]) == u32_at(&h, 12);
    Ok(if whole { (u32_at(&h, 4), u32_at(&h, 8)) } else { (0, 0) })
}

fn write_segment_head(log: &mut impl Log, at: u32, epoch: u32, snapshot_end: u32) -> Result<(), LogError> {
    let mut h = [0u8; HEAD];
    h[..4].copy_from_slice(&SEGMENT);
    h[4..8].copy_from_slice(&epoch.to_le_bytes());
    h[8..12].copy_from_slice(&snapshot_end.to_le_bytes());
    let crc = crc32c(&[&h[..12]]);
    h[12..].copy_from_slice(&crc.to_le_bytes());
    log.write(at, &h)?;
    log.sync()
}

fn segment_len(log: &impl Log) -> Result<u32, DbError> {
    let len = log.size() / 2 / SECTOR * SECTOR;
    if len == 0 {
        return Err(DbError::LogFull);
    }
    Ok(len)
}

impl<'a, L: Log> Db<'a, L> {
    /// Opens the log and loads its rows into `mem`. Formats a log that is completely erased. `seed` varies the hash;
    /// take it from the hardware random generator.
    pub fn open(mem: &'a mut DbMem, mut log: L, seed: u32) -> Result<Self, DbError> {
        let len = segment_len(&log)?;
        mem.index.clear(seed);
        let heads = [segment_head(&mut log, 0)?, segment_head(&mut log, len)?];
        let active = (heads[1].0 > heads[0].0) as u32;
        let (epoch, snapshot_end) = heads[active as usize];
        // A segment without header is an interrupted checkpoint, unless it holds commits newer than everything else:
        // then it was in use and its header is damaged.
        let mut blank = true;
        for (i, _) in heads.iter().enumerate().filter(|(_, h)| h.0 == 0) {
            let s = scan(&mut log, &mut mem.buf, i as u32 * len, (i as u32 + 1) * len)?;
            if s.commit > epoch {
                return Err(DbError::Corrupt);
            }
            blank &= s.blank;
        }
        if epoch == 0 {
            if !blank {
                return Err(DbError::Unformatted);
            }
            write_segment_head(&mut log, 0, 1, HEAD as u32)?;
        }
        let mut db = Self {
            mem,
            log,
            segment_len: len,
            active,
            epoch: epoch.max(1),
            at: HEAD as u32,
            dirty: false,
            failed: false,
        };
        db.replay(snapshot_end)?;
        Ok(db)
    }

    /// Erases the whole log and opens it empty.
    pub fn format(mem: &'a mut DbMem, mut log: L, seed: u32) -> Result<Self, DbError> {
        let len = segment_len(&log)?;
        log.erase(0, 2 * len)?;
        Self::open(mem, log, seed)
    }

    fn replay(&mut self, snapshot_end: u32) -> Result<(), DbError> {
        let base = self.active * self.segment_len;
        let end = base + self.segment_len;
        let DbMem { index, buf } = &mut *self.mem;
        while let Some(f) = read_frame(&mut self.log, buf, base + self.at, end)?.filter(|f| f.epoch == self.epoch) {
            let mut body = &buf[HEAD..HEAD + f.body];
            while !body.is_empty() {
                let op = take_op(&mut body).ok_or(DbError::Corrupt)?;
                if !index.fits(&[op]) {
                    return Err(DbError::IndexFull);
                }
                index.apply(&op);
            }
            self.at += padded(f.body);
        }
        let rest = scan(&mut self.log, buf, base + self.at, end)?;
        if rest.any || self.at < snapshot_end {
            return Err(DbError::Corrupt);
        }
        self.dirty = !rest.blank;
        Ok(())
    }

    pub fn get(&self, tenant: u16, key: &[u8]) -> Option<&[u8]> {
        self.mem.index.get(tenant, key)
    }

    pub fn len(&self) -> usize {
        self.mem.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn put(&mut self, tenant: u16, key: &[u8], value: &[u8]) -> Result<(), DbError> {
        let value = Some(value);
        self.commit(&[Op { tenant, key, value }])
    }

    pub fn delete(&mut self, tenant: u16, key: &[u8]) -> Result<(), DbError> {
        self.commit(&[Op {
            tenant,
            key,
            value: None,
        }])
    }

    /// Makes all changes durable in one frame, then visible. After a power cut either all are there or none.
    pub fn commit(&mut self, ops: &[Op<'_>]) -> Result<(), DbError> {
        if self.failed {
            return Err(DbError::Log);
        }
        let bad = |o: &Op<'_>| o.key.is_empty() || o.key.len() > MAX_LEN || o.value.is_some_and(|v| v.len() > MAX_LEN);
        let body: usize = ops.iter().map(op_bytes).sum();
        if ops.iter().any(bad) || body > MAX_BATCH_BYTES {
            return Err(DbError::Invalid);
        }
        if ops.is_empty() {
            return Ok(());
        }
        if !self.mem.index.fits(ops) {
            return Err(DbError::IndexFull);
        }
        if self.dirty || self.at + padded(body) > self.segment_len {
            self.checkpoint(padded(body))?;
        }
        let mut end = HEAD;
        for op in ops {
            put_op(&mut self.mem.buf, &mut end, op);
        }
        let n = seal(&mut self.mem.buf, end, COMMIT, self.epoch);
        let at = self.active * self.segment_len + self.at;
        let written = self.log.write(at, &self.mem.buf[..n]).and_then(|()| self.log.sync());
        if written.is_err() {
            self.failed = true;
            return Err(DbError::Log);
        }
        self.at += n as u32;
        for op in ops {
            self.mem.index.apply(op);
        }
        Ok(())
    }

    /// Copies the live rows to the other segment and switches to it. Fails before erasing anything if they, plus
    /// `room` bytes, might not fit.
    fn checkpoint(&mut self, room: u32) -> Result<(), DbError> {
        // A change is at most 1 byte longer than its row, and a snapshot frame is only closed when the next change
        // does not fit: it holds more than `least` bytes.
        let changes = self.mem.index.live_bytes() + self.mem.index.len();
        let least = MAX_BATCH_BYTES - (OP_HEAD + 2 * MAX_LEN);
        let most = HEAD + changes + (changes / least + 1) * (HEAD + 3);
        if most as u32 + room > self.segment_len {
            return Err(DbError::LogFull);
        }
        let written = self.write_snapshot();
        self.failed |= written.is_err();
        let at = written?;
        self.active = 1 - self.active;
        self.epoch += 1;
        self.at = at;
        self.dirty = false;
        Ok(())
    }

    fn write_snapshot(&mut self) -> Result<u32, LogError> {
        let base = (1 - self.active) * self.segment_len;
        let epoch = self.epoch + 1;
        let (log, DbMem { index, buf }) = (&mut self.log, &mut *self.mem);
        log.erase(base, self.segment_len)?;
        let (mut at, mut end, mut row) = (HEAD as u32, HEAD, 0);
        loop {
            let next = index.next_row(row);
            let full = next.as_ref().is_none_or(|(op, _)| end + op_bytes(op) > FRAME_MAX);
            if full && end > HEAD {
                let n = seal(buf, end, SNAPSHOT, epoch);
                log.write(base + at, &buf[..n])?;
                (at, end) = (at + n as u32, HEAD);
            }
            let Some((op, after)) = next else { break };
            put_op(buf, &mut end, &op);
            row = after;
        }
        log.sync()?;
        write_segment_head(log, base, epoch, at)?;
        Ok(at)
    }
}
