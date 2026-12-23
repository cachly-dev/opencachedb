//! Eine Zeile, gleich im WAL, im Index und zwischen den Kernen. Das spart jedes Umpacken: der Index übernimmt die
//! Bytes, die schon auf der Platte stehen.
//!
//! ```text
//! Länge Mandant u8 | Länge Schlüssel u8 | Länge Wert u16 (0xFFFF = gelöscht) | Mandant | Schlüssel | Wert
//! ```

use crate::{Error, Result};

/// Längster Mandant und längster Schlüssel in Byte.
pub const MAX_NAME: usize = 255;
/// Längster Wert in Byte. Eine Zeile passt damit immer in einen Rahmen und in einen Block des Index.
pub const MAX_VALUE: usize = 32 << 10;
pub(crate) const HEAD: usize = 4;
const GONE: u16 = u16::MAX;

/// Mandant und Schlüssel. Beide gehen in Hash und Vergleich ein, es gibt keine Suche nur nach dem Schlüssel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key<'a> {
    pub tenant: &'a [u8],
    pub id: &'a [u8],
}

impl<'a> Key<'a> {
    pub fn new(tenant: &'a str, id: &'a str) -> Result<Key<'a>> {
        let ok = |s: &str| (1..=MAX_NAME).contains(&s.len());
        if !ok(tenant) || !ok(id) {
            return Err(Error::Invalid);
        }
        Ok(Key {
            tenant: tenant.as_bytes(),
            id: id.as_bytes(),
        })
    }
}

pub(crate) fn size(key: Key<'_>, value: Option<&[u8]>) -> usize {
    HEAD + key.tenant.len() + key.id.len() + value.map_or(0, <[u8]>::len)
}

/// Schreibt die Zeile nach `out`, das genau [`size`] Byte lang ist.
#[inline]
pub(crate) fn write(out: &mut [u8], key: Key<'_>, value: Option<&[u8]>) {
    let v = value.map_or(GONE, |v| v.len() as u16).to_le_bytes();
    out[..HEAD].copy_from_slice(&[key.tenant.len() as u8, key.id.len() as u8, v[0], v[1]]);
    let (tenant, rest) = out[HEAD..].split_at_mut(key.tenant.len());
    let (id, rest) = rest.split_at_mut(key.id.len());
    tenant.copy_from_slice(key.tenant);
    id.copy_from_slice(key.id);
    rest.copy_from_slice(value.unwrap_or_default());
}

pub(crate) fn push(out: &mut Vec<u8>, key: Key<'_>, value: Option<&[u8]>) {
    let at = out.len();
    out.resize(at + size(key, value), 0);
    write(&mut out[at..], key, value);
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Row<'a> {
    pub key: Key<'a>,
    /// `None`: gelöscht.
    pub value: Option<&'a [u8]>,
    pub bytes: &'a [u8],
}

/// Die Zeile am Anfang von `b`. `None`, wenn dort keine ganze steht.
#[inline]
pub(crate) fn parse(b: &[u8]) -> Option<Row<'_>> {
    let head = b.get(..HEAD)?;
    let (t, k) = (usize::from(head[0]), usize::from(head[1]));
    let v = u16::from_le_bytes([head[2], head[3]]);
    let (gone, v) = (v == GONE, if v == GONE { 0 } else { usize::from(v) });
    let bytes = b.get(..HEAD + t + k + v)?;
    let (names, value) = bytes[HEAD..].split_at(t + k);
    let (tenant, id) = names.split_at(t);
    Some(Row {
        key: Key { tenant, id },
        value: (!gone).then_some(value),
        bytes,
    })
}

/// Alle Zeilen in `b`. `None`, wenn eine davon nicht den Regeln beim Schreiben entspricht.
pub(crate) fn each<'a>(mut b: &'a [u8], mut f: impl FnMut(Row<'a>)) -> Option<()> {
    while !b.is_empty() {
        let row = parse(b)?;
        if row.key.tenant.is_empty() || row.key.id.is_empty() || row.value.is_some_and(|v| v.len() > MAX_VALUE) {
            return None;
        }
        b = &b[row.bytes.len()..];
        f(row);
    }
    Some(())
}

/// Hash mit geheimem Startwert je Ziel, nach dem Muster von wyhash: 8 Byte lesen, 64×64→128 Bit malnehmen, falten.
/// Schneller als SipHash im Bestand, aber keine kryptographische Funktion.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Hasher(pub [u64; 2]);

#[inline]
fn fold(a: u64, b: u64) -> u64 {
    let p = u128::from(a) * u128::from(b);
    p as u64 ^ (p >> 64) as u64
}

impl Hasher {
    #[inline]
    fn eat(&self, mut h: u64, b: &[u8]) -> u64 {
        let mut chunks = b.chunks_exact(8);
        for c in &mut chunks {
            h = fold(h ^ u64::from_le_bytes(c.try_into().unwrap_or_default()), self.0[1]);
        }
        let mut last = [0; 8];
        let rest = chunks.remainder();
        last[..rest.len()].copy_from_slice(rest);
        fold(h ^ u64::from_le_bytes(last), self.0[1] ^ b.len() as u64)
    }
    /// Die Länge beider Teile geht ein: ("ab","c") ist nicht ("a","bc").
    #[inline]
    pub fn hash(&self, key: Key<'_>) -> u64 {
        let h = self.eat(self.eat(self.0[0], key.tenant), key.id);
        fold(h ^ self.0[0], 0x9e37_79b9_7f4a_7c15)
    }
}

/// Der Kern, dem ein Schlüssel gehört. Benutzt die unteren 32 Bit, der Index die oberen.
#[inline]
pub(crate) fn owner(hash: u64, shards: usize) -> usize {
    ((u64::from(hash as u32) * shards as u64) >> 32) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_survives_and_a_cut_one_is_none() {
        for value in [None, Some(&b""[..]), Some(&b"abc"[..])] {
            let key = Key::new("t", "käse").unwrap();
            let mut b = Vec::new();
            push(&mut b, key, value);
            assert_eq!(b.len(), size(key, value));
            let row = parse(&b).unwrap();
            assert_eq!((row.key, row.value), (key, value));
            for n in 0..b.len() {
                assert!(parse(&b[..n]).is_none());
            }
        }
        assert!(Key::new("", "a").is_err() && Key::new("a", "").is_err());
        assert!(Key::new("a", &"x".repeat(256)).is_err());
    }

    #[test]
    fn both_parts_count_and_owners_are_even() {
        let h = Hasher([0x1234_5678_9abc_def1, 0xfeed_beef_0bad_cafd]);
        let k = |t: &str, i: &str| h.hash(Key::new(t, i).unwrap());
        assert_ne!(k("ab", "c"), k("a", "bc"));
        let mut n = [0u32; 4];
        for i in 0..100_000 {
            let id = format!("r{i:08}");
            n[owner(h.hash(Key::new("tenant-1", &id).unwrap()), 4)] += 1;
        }
        assert!(n.iter().all(|n| (24_000..26_000).contains(n)), "{n:?}");
    }
}
