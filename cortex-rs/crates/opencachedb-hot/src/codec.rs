//! Gepackte Zeile, gleich im Index und im WAL: 2 Byte Merker, `ts_ms`, dann nur vorhandene Felder.

use opencachedb_ingest::{EventKind, UsageEvent, MAX_HASH_BYTES};

const HASH: u16 = 1 << 2;
const HIT: u16 = 1 << 3;
const HIT_TRUE: u16 = 1 << 4;
const NUM: u16 = 1 << 5; // Fünf Zahlen: Bit 5 bis 9.
const ERROR: u16 = 1 << 10;
const ERROR_TRUE: u16 = 1 << 11;

fn numbers(e: &UsageEvent) -> [Option<u64>; 5] {
    [
        e.latency_us,
        e.cost_tokens,
        e.lesson_row_id,
        e.injected_tokens,
        e.prevented_tokens,
    ]
}

/// `None`, wenn `query_hash` zu lang ist.
pub fn encode(e: &UsageEvent) -> Option<Vec<u8>> {
    let hash = e.query_hash.as_deref();
    if hash.is_some_and(|h| h.len() > MAX_HASH_BYTES) {
        return None;
    }
    let mut flags = match e.event {
        EventKind::Query => 0u16,
        EventKind::Recall => 1,
        EventKind::Credit => 2,
    };
    for (value, set, yes) in [(e.hit, HIT, HIT_TRUE), (e.prevented_error, ERROR, ERROR_TRUE)] {
        if let Some(v) = value {
            flags |= set | if v { yes } else { 0 };
        }
    }
    let mut out = Vec::with_capacity(48);
    out.extend([0, 0]);
    out.extend(e.ts_ms.to_le_bytes());
    if let Some(h) = hash {
        flags |= HASH;
        out.push(h.len() as u8);
        out.extend(h.as_bytes());
    }
    for (i, n) in numbers(e).into_iter().enumerate() {
        if let Some(mut n) = n {
            flags |= NUM << i;
            while n >= 0x80 {
                out.push(n as u8 | 0x80);
                n >>= 7;
            }
            out.push(n as u8);
        }
    }
    out[..2].copy_from_slice(&flags.to_le_bytes());
    Some(out)
}

struct Bytes<'a>(&'a [u8]);

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(head)
    }
    fn number(&mut self) -> Option<u64> {
        let mut n = 0u64;
        for shift in (0..64).step_by(7) {
            let b = self.take(1)?[0];
            n |= u64::from(b & 0x7f) << shift;
            if b < 0x80 {
                return Some(n);
            }
        }
        None
    }
}

/// `None`, wenn die Bytes keine Zeile sind.
pub fn decode(bytes: &[u8]) -> Option<UsageEvent> {
    let mut b = Bytes(bytes);
    let flags = u16::from_le_bytes(b.take(2)?.try_into().ok()?);
    let ts_ms = i64::from_le_bytes(b.take(8)?.try_into().ok()?);
    let event = match flags & 3 {
        0 => EventKind::Query,
        1 => EventKind::Recall,
        2 => EventKind::Credit,
        _ => return None,
    };
    let query_hash = if flags & HASH != 0 {
        let n = usize::from(b.take(1)?[0]);
        if n > MAX_HASH_BYTES {
            return None;
        }
        Some(std::str::from_utf8(b.take(n)?).ok()?.to_owned())
    } else {
        None
    };
    let mut n = [None; 5];
    for (i, v) in n.iter_mut().enumerate() {
        if flags & (NUM << i) != 0 {
            *v = Some(b.number()?);
        }
    }
    let bit = |set, yes| (flags & set != 0).then_some(flags & yes != 0);
    b.0.is_empty().then_some(UsageEvent {
        ts_ms,
        event,
        query_hash,
        hit: bit(HIT, HIT_TRUE),
        latency_us: n[0],
        cost_tokens: n[1],
        lesson_row_id: n[2],
        injected_tokens: n[3],
        prevented_tokens: n[4],
        prevented_error: bit(ERROR, ERROR_TRUE),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_field_survives_and_damage_is_none() {
        let full = UsageEvent {
            ts_ms: i64::MIN,
            event: EventKind::Credit,
            query_hash: Some("ä".repeat(MAX_HASH_BYTES / 2)),
            hit: Some(false),
            latency_us: Some(0),
            cost_tokens: Some(127),
            lesson_row_id: Some(128),
            injected_tokens: Some(u64::MAX),
            prevented_tokens: Some(1 << 40),
            prevented_error: Some(true),
        };
        let empty = UsageEvent {
            query_hash: None,
            hit: None,
            latency_us: None,
            cost_tokens: None,
            lesson_row_id: None,
            injected_tokens: None,
            prevented_tokens: None,
            prevented_error: None,
            ..full.clone()
        };
        for e in [full, empty] {
            let b = encode(&e).unwrap();
            assert_eq!(decode(&b).as_ref(), Some(&e));
            for n in 0..b.len() {
                assert_eq!(decode(&b[..n]), None);
            }
        }
    }
}
