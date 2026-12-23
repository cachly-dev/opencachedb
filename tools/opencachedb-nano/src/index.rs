//! The point index: `(tenant, key)` to value, as in `opencachedb-hot` v0.4. All rows sit one after another in a slab;
//! the table holds one marker per row.
//!
//! ```text
//! row = tenant u16 | key length u8 | value length u8 | key | value | padding to 2 bytes
//! ```
//!
//! Smaller than v0.4 where a watch allows it: one slab instead of 16 KiB chunks, `u16` markers instead of `u32`, no
//! shards and no locks, because there is a single writer. A row that keeps its size is replaced in place; otherwise
//! the old one stays as dead space until the slab is full and gets packed, in place and without a second buffer.
//!
//! Both parts of the key are hashed and compared. No function looks up a key without its tenant.

use crate::db::Op;

pub const ARENA_BYTES: usize = 88 * 1024;
const SLOTS: usize = 4096;
/// Three quarters of the table. A probe therefore always meets an empty slot.
pub const MAX_ROWS: usize = SLOTS / 4 * 3;
const HEAD: usize = 4;
/// Longest key and longest value.
pub const MAX_LEN: usize = 255;

// Marker = offset / 2 + 1, 0 = empty.
const _: () = assert!(ARENA_BYTES / 2 < u16::MAX as usize);

/// Bytes a row occupies in the slab.
pub const fn row_bytes(key: usize, value: usize) -> usize {
    (HEAD + key + value + 1) & !1
}

fn marker(at: usize) -> u16 {
    (at / 2 + 1) as u16
}

struct Row<'a> {
    tenant: u16,
    key: &'a [u8],
    value: &'a [u8],
    len: usize,
}

fn parse(arena: &[u8], at: usize) -> Row<'_> {
    let b = &arena[at..];
    let (k, v) = (b[2] as usize, b[3] as usize);
    Row {
        tenant: u16::from_le_bytes([b[0], b[1]]),
        key: &b[HEAD..HEAD + k],
        value: &b[HEAD + k..HEAD + k + v],
        len: row_bytes(k, v),
    }
}

pub(crate) struct Index {
    slots: [u16; SLOTS],
    arena: [u8; ARENA_BYTES],
    /// End of the last row.
    end: u32,
    /// Bytes of rows no marker points to.
    dead: u32,
    rows: u32,
    seed: u32,
}

impl Index {
    pub const fn new() -> Self {
        Self {
            slots: [0; SLOTS],
            arena: [0; ARENA_BYTES],
            end: 0,
            dead: 0,
            rows: 0,
            seed: 0,
        }
    }

    pub fn clear(&mut self, seed: u32) {
        self.slots.fill(0);
        (self.end, self.dead, self.rows, self.seed) = (0, 0, 0, seed);
    }

    pub fn len(&self) -> usize {
        self.rows as usize
    }

    /// Bytes of all rows that are not dead.
    pub fn live_bytes(&self) -> usize {
        (self.end - self.dead) as usize
    }

    /// FNV-1a with the finaliser of MurmurHash3. The seed makes collisions depend on the device; against an attacker
    /// who can measure lookups it is no protection, unlike the SipHash of v0.4.
    fn home(&self, tenant: u16, key: &[u8]) -> usize {
        let mut h = 0x811c_9dc5 ^ self.seed;
        for b in tenant.to_le_bytes().iter().chain(key) {
            h = (h ^ u32::from(*b)).wrapping_mul(0x0100_0193);
        }
        h = (h ^ h >> 16).wrapping_mul(0x85eb_ca6b);
        h = (h ^ h >> 13).wrapping_mul(0xc2b2_ae35);
        (h ^ h >> 16) as usize % SLOTS
    }

    /// Slot of the row, or the empty slot where it belongs.
    fn find(&self, tenant: u16, key: &[u8]) -> Result<usize, usize> {
        let mut s = self.home(tenant, key);
        loop {
            match self.slots[s] {
                0 => return Err(s),
                m => {
                    let r = parse(&self.arena, (m as usize - 1) * 2);
                    if r.tenant == tenant && r.key == key {
                        return Ok(s);
                    }
                }
            }
            s = (s + 1) % SLOTS;
        }
    }

    fn at(&self, slot: usize) -> usize {
        (self.slots[slot] as usize - 1) * 2
    }

    pub fn get(&self, tenant: u16, key: &[u8]) -> Option<&[u8]> {
        let s = self.find(tenant, key).ok()?;
        Some(parse(&self.arena, self.at(s)).value)
    }

    /// Whether every change fits, at any point of the batch. Never too optimistic, also when a key appears twice.
    /// Space that the batch itself frees does not count.
    pub fn fits(&self, ops: &[Op<'_>]) -> bool {
        let (mut bytes, mut rows) = (self.live_bytes(), self.len());
        for op in ops {
            let Some(value) = op.value else { continue };
            let new = row_bytes(op.key.len(), value.len());
            match self.find(op.tenant, op.key) {
                Ok(s) => bytes += new.saturating_sub(parse(&self.arena, self.at(s)).len),
                Err(_) => (bytes, rows) = (bytes + new, rows + 1),
            }
        }
        bytes <= ARENA_BYTES && rows <= MAX_ROWS
    }

    /// Applies one change. The caller has checked [`Index::fits`].
    pub fn apply(&mut self, op: &Op<'_>) {
        let found = self.find(op.tenant, op.key);
        let Some(value) = op.value else {
            if let Ok(s) = found {
                self.remove(s);
            }
            return;
        };
        let len = row_bytes(op.key.len(), value.len());
        let slot = match found {
            Ok(s) => {
                let at = self.at(s);
                let old = parse(&self.arena, at).len;
                if old == len {
                    self.put_row(at, op, value);
                    return;
                }
                if self.end as usize + len > ARENA_BYTES {
                    self.remove(s);
                    return self.apply(op);
                }
                self.dead += old as u32;
                s
            }
            Err(s) => {
                if self.end as usize + len > ARENA_BYTES {
                    // Packing moves rows, not slots: `s` stays valid.
                    self.pack();
                }
                self.rows += 1;
                s
            }
        };
        let at = self.end as usize;
        self.put_row(at, op, value);
        self.end += len as u32;
        self.slots[slot] = marker(at);
    }

    fn put_row(&mut self, at: usize, op: &Op<'_>, value: &[u8]) {
        let k = op.key.len();
        let b = &mut self.arena[at..at + HEAD + k + value.len()];
        b[..2].copy_from_slice(&op.tenant.to_le_bytes());
        b[2] = k as u8;
        b[3] = value.len() as u8;
        b[HEAD..HEAD + k].copy_from_slice(op.key);
        b[HEAD + k..].copy_from_slice(value);
    }

    /// Empties a slot and closes the gap, so that probing needs no deleted markers.
    fn remove(&mut self, mut hole: usize) {
        self.dead += parse(&self.arena, self.at(hole)).len as u32;
        self.rows -= 1;
        let mut s = hole;
        loop {
            s = (s + 1) % SLOTS;
            if self.slots[s] == 0 {
                break;
            }
            let r = parse(&self.arena, self.at(s));
            let home = self.home(r.tenant, r.key);
            // The row may move back only if its home is not between the gap and its place.
            if (s + SLOTS - home) % SLOTS >= (s + SLOTS - hole) % SLOTS {
                self.slots[hole] = self.slots[s];
                hole = s;
            }
        }
        self.slots[hole] = 0;
    }

    /// Slot that points to the row at `at`; `None` if it is dead.
    fn slot_of(&self, at: usize, r: &Row<'_>) -> Option<usize> {
        let mut s = self.home(r.tenant, r.key);
        loop {
            match self.slots[s] {
                0 => return None,
                m if m == marker(at) => return Some(s),
                _ => s = (s + 1) % SLOTS,
            }
        }
    }

    /// Moves all live rows to the front. Rows already moved lie before `at`, so no marker is ever ambiguous.
    fn pack(&mut self) {
        let (mut at, mut to) = (0, 0);
        while at < self.end as usize {
            let r = parse(&self.arena, at);
            let len = r.len;
            if let Some(s) = self.slot_of(at, &r) {
                self.arena.copy_within(at..at + len, to);
                self.slots[s] = marker(to);
                to += len;
            }
            at += len;
        }
        (self.end, self.dead) = (to as u32, 0);
    }

    /// The first live row at or after `at`, and where to continue.
    pub fn next_row(&self, mut at: usize) -> Option<(Op<'_>, usize)> {
        while at < self.end as usize {
            let r = parse(&self.arena, at);
            let next = at + r.len;
            if self.slot_of(at, &r).is_some() {
                let op = Op {
                    tenant: r.tenant,
                    key: r.key,
                    value: Some(r.value),
                };
                return Some((op, next));
            }
            at = next;
        }
        None
    }
}
