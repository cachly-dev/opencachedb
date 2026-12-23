//! Der Punkt-Index: `(tenant_id, record_id)` auf die gepackte Zeile, im Speicher, in Scherben mit je
//! eigener Lese-Schreib-Sperre.
//!
//! Der Schlüssel ist immer das Paar. Beide Teile gehen in den Hash ein und werden beide verglichen. Es gibt
//! keine Funktion, die nur nach `record_id` sucht.
//!
//! **Speicher.** Eine Scherbe hält keine Zuteilung je Zeile. Alle Zeilen stehen hintereinander in Blöcken zu
//! 16 KiB; die Tabelle der Scherbe führt nur eine `u32`-Marke je Zeile (Blocknummer und Platz im Block). Der
//! Mandant steht nicht als Text in der Zeile, sondern als Nummer, die jede Scherbe selbst vergibt:
//!
//! ```text
//! Zeile = Länge Schlüssel | Mandantennummer | seq | Länge Wert + 1 (0 = Tombstone) | Schlüssel | Wert
//!         (die ersten vier als Varint, im Mittel 1 + 1 + 3 + 1 Byte)
//! ```
//!
//! Wird eine Zeile ersetzt, passt die neue oft an dieselbe Stelle. Sonst wird sie angehängt, und die alte bleibt
//! als toter Platz stehen, bis mehr als ein Viertel der Scherbe tot ist: dann wird sie unter ihrer Schreibsperre
//! neu gepackt. Toter Platz zählt in [`PointIndex::used`] mit, solange er belegt ist.
//!
//! **Mandantennummern.** Eine Nummer gehört einer Scherbe und wird nie wieder vergeben. Hat ein Mandant keine
//! Zeile mehr in der Scherbe, wird nur sein Name freigegeben; die Nummer bleibt als leerer Platz (20 Byte).
//! `get` legt nie eine Nummer an und nimmt nie eine andere Sperre als die der Scherbe.

use std::hash::{BuildHasher, RandomState};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use hashbrown::hash_table::HashTable;

const SHARDS: usize = 256;
const CHUNK_BITS: u32 = 14;
const CHUNK: usize = 1 << CHUNK_BITS;
/// Eine Marke hat 32 Bit: Blocknummer oben, Platz im Block unten. Das sind 4 GiB je Scherbe.
const MAX_CHUNKS: usize = 1 << (32 - CHUNK_BITS);
/// Ab so viel totem Platz (und einem Viertel der Scherbe) wird neu gepackt.
const MIN_DEAD: usize = 4096;
/// Längster Kopf: vier Varints zu je höchstens 10 Byte.
const MAX_HEAD: usize = 40;

/// Kopf einer Zeile (im Mittel 6 Byte) plus ihr Platz in der Tabelle (4 Byte Marke, 1 Byte Steuerbyte, bei
/// zwei Dritteln Füllung): `tools/opencachedb/bench/point.py` misst nach. Eine Schätzung, kein Messwert.
const HEAD_EST: usize = 8;
const SLOT_EST: usize = 12;

/// Geschätzter Speicher einer Zeile mit Schlüssel und Wert dieser Länge. Der Mandant ist nicht dabei: er steht
/// nur als Nummer in der Zeile.
pub fn cost(key: usize, value: usize) -> usize {
    HEAD_EST + key + value + SLOT_EST
}

#[cfg(test)]
fn varint_len(n: u64) -> usize {
    (70 - (n | 1).leading_zeros() as usize) / 7
}

fn put_varint(buf: &mut [u8], at: &mut usize, mut n: u64) {
    while n >= 0x80 {
        buf[*at] = n as u8 | 0x80;
        n >>= 7;
        *at += 1;
    }
    buf[*at] = n as u8;
    *at += 1;
}

fn get_varint(b: &[u8], at: &mut usize) -> u64 {
    let mut n = 0u64;
    for shift in (0..64).step_by(7) {
        let x = b[*at];
        *at += 1;
        n |= u64::from(x & 0x7f) << shift;
        if x < 0x80 {
            break;
        }
    }
    n
}

/// Der Kopf einer Zeile, fertig kodiert.
struct Head {
    buf: [u8; MAX_HEAD],
    len: usize,
}

impl Head {
    fn new(key: usize, tenant: u32, seq: u64, value: Option<usize>) -> Head {
        let mut h = Head {
            buf: [0; MAX_HEAD],
            len: 0,
        };
        for n in [key as u64, u64::from(tenant), seq, value.map_or(0, |v| v as u64 + 1)] {
            put_varint(&mut h.buf, &mut h.len, n);
        }
        h
    }
    fn bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

/// Eine gelesene Zeile. Zeigt in den Block.
struct Rec<'a> {
    tenant: u32,
    seq: u64,
    key: &'a [u8],
    /// `None` bei einem Tombstone.
    value: Option<&'a [u8]>,
    /// Bytes, die die Zeile im Block belegt.
    len: usize,
}

/// Liest die Zeile am Anfang von `b`.
fn parse(b: &[u8]) -> Rec<'_> {
    let mut at = 0;
    let key = get_varint(b, &mut at) as usize;
    let tenant = get_varint(b, &mut at) as u32;
    let seq = get_varint(b, &mut at);
    let value = get_varint(b, &mut at) as usize;
    let key_at = at;
    at += key;
    let value = value.checked_sub(1).map(|n| {
        let v = &b[at..at + n];
        at += n;
        v
    });
    Rec {
        tenant,
        seq,
        key: &b[key_at..key_at + key],
        value,
        len: at,
    }
}

fn locate(d: u32) -> (usize, usize) {
    ((d >> CHUNK_BITS) as usize, d as usize & (CHUNK - 1))
}

fn rec_at(chunks: &[Vec<u8>], d: u32) -> Rec<'_> {
    let (c, o) = locate(d);
    parse(&chunks[c][o..])
}

fn name_of(names: &[Option<Box<str>>], t: u32) -> &str {
    names.get(t as usize).and_then(|n| n.as_deref()).unwrap_or_default()
}

/// Ob die Zeile `d` genau dem Paar gehört. Beide Teile werden verglichen.
fn is(chunks: &[Vec<u8>], names: &[Option<Box<str>>], d: u32, tenant: &str, key: &str) -> bool {
    let r = rec_at(chunks, d);
    r.key == key.as_bytes()
        && names
            .get(r.tenant as usize)
            .and_then(|n| n.as_deref())
            .is_some_and(|n| n == tenant)
}

/// Hängt die Teile als eine Zeile an den letzten Block. Passt sie dort nicht mehr hinein, beginnt ein neuer;
/// ist sie größer als ein Block, bekommt sie einen eigenen.
fn append(chunks: &mut Vec<Vec<u8>>, parts: [&[u8]; 3]) -> u32 {
    let n: usize = parts.iter().map(|p| p.len()).sum();
    if chunks.last().is_none_or(|c| c.len() + n > CHUNK) {
        assert!(chunks.len() < MAX_CHUNKS, "Scherbe des Punkt-Index voll");
        chunks.push(Vec::with_capacity(n.max(CHUNK)));
    }
    let c = chunks.len() - 1;
    let chunk = &mut chunks[c];
    // Der Platz ist kleiner als ein Block, wenn die Zeile in einen Block passt, sonst null.
    let at = u32::try_from(chunk.len()).expect("Platz im Block");
    for p in parts {
        chunk.extend_from_slice(p);
    }
    (u32::try_from(c).expect("Blocknummer") << CHUNK_BITS) | at
}

#[derive(Default)]
struct Shard {
    /// Marken der Zeilen, nach dem Hash von `(Mandant, Schlüssel)`.
    table: HashTable<u32>,
    chunks: Vec<Vec<u8>>,
    /// Bytes aller Zeilen in `chunks`, auch der toten.
    stored: usize,
    /// Bytes, die keine Marke mehr erreicht: ersetzte und gelöschte Zeilen, Reste hinter verkürzten.
    dead: usize,
    /// Name je Mandantennummer; `None`, wenn der Mandant keine Zeile mehr hat.
    names: Vec<Option<Box<str>>>,
    /// Zeilen je Mandantennummer, Tombstones eingeschlossen.
    rows: Vec<u32>,
    by_name: HashTable<u32>,
}

impl Shard {
    fn rec(&self, d: u32) -> Rec<'_> {
        rec_at(&self.chunks, d)
    }

    /// Nummer des Mandanten in dieser Scherbe. Legt nichts an.
    fn tenant_id(&self, hasher: &RandomState, tenant: &str) -> Option<u32> {
        let h = hasher.hash_one(tenant.as_bytes());
        let find = |&i: &u32| self.names[i as usize].as_deref() == Some(tenant);
        self.by_name.find(h, find).copied()
    }

    fn intern(&mut self, hasher: &RandomState, tenant: &str) -> u32 {
        if let Some(i) = self.tenant_id(hasher, tenant) {
            return i;
        }
        let i = u32::try_from(self.names.len()).expect("Mandantennummer");
        self.names.push(Some(tenant.into()));
        self.rows.push(0);
        let Shard { by_name, names, .. } = self;
        by_name.insert_unique(hasher.hash_one(tenant.as_bytes()), i, |&j| {
            hasher.hash_one(name_of(names, j).as_bytes())
        });
        i
    }

    /// Gibt den Namen frei. Die Nummer bleibt vergeben.
    fn forget(&mut self, hasher: &RandomState, t: u32) {
        let Some(name) = self.names[t as usize].take() else {
            return;
        };
        if let Ok(e) = self.by_name.find_entry(hasher.hash_one(name.as_bytes()), |&i| i == t) {
            e.remove();
        }
    }

    /// Setzt die Zeile, wenn `seq` neuer ist. Gibt zurück, um wie viel sich der vorgemerkte Speicher ändert:
    /// negativ wird frei, positiv kommt hinzu. Vorgemerkt ist schon `cost` der neuen Zeile.
    fn apply(
        &mut self,
        hasher: &RandomState,
        h: u64,
        (tenant, key): (&str, &str),
        seq: u64,
        value: Option<&[u8]>,
    ) -> isize {
        let found = self
            .table
            .find(h, |&d| is(&self.chunks, &self.names, d, tenant, key))
            .copied();
        let vlen = value.map(<[u8]>::len);
        let Some(d) = found else {
            let t = self.intern(hasher, tenant);
            self.rows[t as usize] += 1;
            let head = Head::new(key.len(), t, seq, vlen);
            let value = value.unwrap_or_default();
            let d = append(&mut self.chunks, [head.bytes(), key.as_bytes(), value]);
            self.stored += head.len + key.len() + value.len();
            let Shard { table, chunks, names, .. } = self;
            table.insert_unique(h, d, |&x| row_hash(hasher, chunks, names, x));
            return 0;
        };
        let old = self.rec(d);
        let (old_seq, old_len, old_value) = (old.seq, old.len, old.value.map_or(0, <[u8]>::len));
        let cost_new = cost(key.len(), vlen.unwrap_or(0)) as isize;
        if old_seq > seq {
            return -cost_new;
        }
        let cost_old = cost(key.len(), old_value) as isize;
        let t = old.tenant;
        let head = Head::new(key.len(), t, seq, vlen);
        let value = value.unwrap_or_default();
        let len = head.len + key.len() + value.len();
        let mut delta = -cost_old;
        if len <= old_len {
            // Dieselbe Stelle. Was von der alten Zeile übrig bleibt, ist toter Platz.
            let (c, o) = locate(d);
            let dst = &mut self.chunks[c][o..o + len];
            let (a, rest) = dst.split_at_mut(head.len);
            let (b, v) = rest.split_at_mut(key.len());
            a.copy_from_slice(head.bytes());
            b.copy_from_slice(key.as_bytes());
            v.copy_from_slice(value);
            self.dead += old_len - len;
            delta += (old_len - len) as isize;
        } else {
            let new = append(&mut self.chunks, [head.bytes(), key.as_bytes(), value]);
            self.stored += len;
            if let Some(slot) = self.table.find_mut(h, |&x| x == d) {
                *slot = new;
            }
            self.dead += old_len;
            delta += old_len as isize;
        }
        delta - self.repack()
    }

    /// Packt die Scherbe neu, wenn zu viel davon tot ist. Gibt die freigewordenen Bytes zurück.
    fn repack(&mut self) -> isize {
        let empty = self.table.is_empty();
        if !(empty && self.stored > 0 || self.dead >= MIN_DEAD && self.dead * 4 >= self.stored) {
            return 0;
        }
        let freed = self.dead;
        let mut chunks = Vec::new();
        let mut stored = 0;
        let Shard { table, chunks: old, .. } = self;
        for d in table.iter_mut() {
            let (c, o) = locate(*d);
            let src = &old[c][o..];
            let n = parse(src).len;
            *d = append(&mut chunks, [&src[..n], &[], &[]]);
            stored += n;
        }
        self.chunks = chunks;
        self.stored = stored;
        self.dead = 0;
        freed as isize
    }
}

fn row_hash(hasher: &RandomState, chunks: &[Vec<u8>], names: &[Option<Box<str>>], d: u32) -> u64 {
    let r = rec_at(chunks, d);
    hasher.hash_one((name_of(names, r.tenant).as_bytes(), r.key))
}

pub struct PointIndex {
    shards: Box<[RwLock<Shard>]>,
    /// Zufälliger Startwert je Prozess: kein Mandant kann Kollisionen vorausberechnen.
    hasher: RandomState,
    used: AtomicUsize,
}

impl std::fmt::Debug for PointIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PointIndex({} Byte)", self.used())
    }
}

/// Keine Stelle unter der Sperre lässt die Scherbe halb geändert zurück.
fn read<T>(l: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    l.read().unwrap_or_else(PoisonError::into_inner)
}
fn write<T>(l: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    l.write().unwrap_or_else(PoisonError::into_inner)
}

impl PointIndex {
    pub fn new() -> PointIndex {
        PointIndex {
            shards: (0..SHARDS).map(|_| RwLock::new(Shard::default())).collect(),
            hasher: RandomState::new(),
            used: AtomicUsize::new(0),
        }
    }

    fn hash(&self, tenant: &[u8], key: &[u8]) -> u64 {
        // Tupel von Slices: die Längen gehen mit ein, ("ab","c") ist nicht ("a","bc").
        self.hasher.hash_one((tenant, key))
    }

    fn shard(&self, hash: u64) -> &RwLock<Shard> {
        // hashbrown nutzt die untersten und die obersten 7 Bit, die Scherbe die in der Mitte.
        &self.shards[(hash >> 32) as usize % SHARDS]
    }

    /// Geschätzte Belegung einschließlich Vormerkungen und totem Platz.
    pub fn used(&self) -> usize {
        self.used.load(Ordering::Relaxed)
    }

    /// Merkt Speicher vor. `false`, wenn `max` überschritten würde.
    pub fn reserve(&self, bytes: usize, max: usize) -> bool {
        let add = |u: usize| u.checked_add(bytes).filter(|n| *n <= max);
        self.used
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, add)
            .is_ok()
    }

    pub fn release(&self, bytes: usize) {
        self.used.fetch_sub(bytes, Ordering::Relaxed);
    }

    pub fn charge(&self, delta: isize) {
        match delta {
            0 => {}
            d if d < 0 => self.release(d.unsigned_abs()),
            d => {
                self.used.fetch_add(d.unsigned_abs(), Ordering::Relaxed);
            }
        }
    }

    /// Setzt die Zeile, wenn `seq` neuer ist als der Stand im Index. `value = None` ist ein
    /// Tombstone. Der Speicher ist vorgemerkt; frei wird, was danach nicht mehr gebraucht wird.
    pub fn apply(&self, tenant: &str, key: &str, seq: u64, value: Option<&[u8]>) {
        let h = self.hash(tenant.as_bytes(), key.as_bytes());
        let delta = write(self.shard(h)).apply(&self.hasher, h, (tenant, key), seq, value);
        self.charge(delta);
    }

    /// Ruft `f` mit der gepackten Zeile auf. `None`, wenn es sie nicht gibt oder sie gelöscht ist.
    pub fn get<R>(&self, tenant: &str, key: &str, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        let h = self.hash(tenant.as_bytes(), key.as_bytes());
        let shard = read(self.shard(h));
        let d = shard.table.find(h, |&d| is(&shard.chunks, &shard.names, d, tenant, key))?;
        shard.rec(*d).value.map(f)
    }

    /// `seq` der lebenden Zeile.
    #[cfg(feature = "experimental-storage-native-rerank")]
    pub fn seq(&self, tenant: &str, key: &str) -> Option<u64> {
        let h = self.hash(tenant.as_bytes(), key.as_bytes());
        let shard = read(self.shard(h));
        let d = shard
            .table
            .find(h, |&d| is(&shard.chunks, &shard.names, d, tenant, key))?;
        let r = shard.rec(*d);
        r.value.map(|_| r.seq)
    }

    /// Alle lebenden Zeilen eines Mandanten: Schlüssel, `seq`, gepackter Wert.
    pub fn live(&self, tenant: &str, mut f: impl FnMut(&[u8], u64, &[u8])) {
        for s in &self.shards {
            let s = read(s);
            let Some(t) = s.tenant_id(&self.hasher, tenant) else {
                continue;
            };
            for &d in s.table.iter() {
                let r = s.rec(d);
                if let (true, Some(v)) = (r.tenant == t, r.value) {
                    f(r.key, r.seq, v);
                }
            }
        }
    }

    /// Entfernt die Tombstones eines Mandanten bis einschließlich `seq`.
    pub fn drop_tombstones(&self, tenant: &str, seq: u64) {
        for s in &self.shards {
            let mut s = write(s);
            let Some(t) = s.tenant_id(&self.hasher, tenant) else {
                continue;
            };
            let Shard { table, chunks, .. } = &mut *s;
            let gone: Vec<u32> = table
                .extract_if(|d| {
                    let r = rec_at(chunks, *d);
                    r.tenant == t && r.value.is_none() && r.seq <= seq
                })
                .collect();
            if gone.is_empty() {
                continue;
            }
            let mut delta = 0isize;
            for d in &gone {
                // Ein Tombstone hat vorgemerkt, was `cost` für seinen Schlüssel ohne Wert sagt.
                let r = s.rec(*d);
                let (len, key) = (r.len, r.key.len());
                s.dead += len;
                delta += len as isize - cost(key, 0) as isize;
            }
            s.rows[t as usize] -= u32::try_from(gone.len()).expect("Zeilen je Scherbe");
            if s.rows[t as usize] == 0 {
                s.forget(&self.hasher, t);
            }
            delta -= s.repack();
            drop(s);
            self.charge(delta);
        }
    }

    /// Einträge einschließlich Tombstones.
    pub fn len(&self) -> usize {
        self.shards.iter().map(|s| read(s).table.len()).sum()
    }

    /// Bytes in den Blöcken, tote eingeschlossen, und Mandanten mit mindestens einer Zeile.
    #[cfg(test)]
    fn footprint(&self) -> (usize, usize) {
        let mut out = (0, 0);
        for s in &self.shards {
            let s = read(s);
            out.0 += s.stored;
            out.1 += s.names.iter().flatten().count();
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(i: &PointIndex, t: &str, k: &str, seq: u64, v: Option<&[u8]>) {
        assert!(i.reserve(cost(k.len(), v.map_or(0, <[u8]>::len)), usize::MAX));
        i.apply(t, k, seq, v);
    }
    fn get(i: &PointIndex, t: &str, k: &str) -> Option<Vec<u8>> {
        i.get(t, k, <[u8]>::to_vec)
    }

    /// Direkt am Vergleich: der Hash trennt Mandanten fast immer schon vorher und verdeckt Fehler hier.
    #[test]
    fn a_row_matches_only_its_own_pair() {
        let mut s = Shard::default();
        let hasher = RandomState::new();
        let t = s.intern(&hasher, "ab");
        let head = Head::new(1, t, 1, Some(1));
        let d = append(&mut s.chunks, [head.bytes(), b"c", b"v"]);
        assert!(is(&s.chunks, &s.names, d, "ab", "c"));
        for (t, k) in [
            ("b", "c"),
            ("ab", "d"),
            ("a", "bc"),
            ("abc", ""),
            ("", "abc"),
            ("AB", "c"),
        ] {
            assert!(!is(&s.chunks, &s.names, d, t, k), "{t}/{k}");
        }
    }

    #[test]
    fn the_key_is_the_pair() {
        let i = PointIndex::new();
        set(&i, "a", "bc", 1, Some(b"1"));
        set(&i, "ab", "c", 2, Some(b"2"));
        assert_eq!(get(&i, "a", "bc").unwrap(), b"1");
        assert_eq!(get(&i, "ab", "c").unwrap(), b"2");
        assert_eq!(
            (get(&i, "abc", ""), get(&i, "", "abc"), get(&i, "a", "c")),
            (None, None, None)
        );
    }

    #[test]
    fn the_newest_seq_wins_in_any_order_and_accounting_returns_to_zero() {
        let i = PointIndex::new();
        set(&i, "a", "k", 5, None);
        set(&i, "a", "k", 4, Some(b"alt"));
        assert_eq!(get(&i, "a", "k"), None, "ein spätes altes Put belebt nichts wieder");
        i.drop_tombstones("a", 4);
        assert_eq!(i.len(), 1);
        i.drop_tombstones("b", 5);
        assert_eq!(i.len(), 1);
        i.drop_tombstones("a", 5);
        assert_eq!((i.len(), i.used()), (0, 0));
        assert_eq!(i.footprint(), (0, 0), "weder Zeilen noch Mandantennamen bleiben");
    }

    #[test]
    fn the_budget_is_hard() {
        let i = PointIndex::new();
        assert!(i.reserve(60, 100));
        assert!(!i.reserve(41, 100));
        assert!(i.reserve(40, 100));
        assert!(!i.reserve(usize::MAX, usize::MAX));
        i.release(100);
        assert_eq!(i.used(), 0);
    }

    /// Ersetzen hängt neue Zeilen an, wenn sie nicht passen. Der tote Platz bleibt begrenzt und zählt mit.
    #[test]
    fn replacing_rows_keeps_the_garbage_bounded_and_counted() {
        let i = PointIndex::new();
        let rows = 20_000u64;
        let value = |round: u64, n: u64| vec![b'x'; 8 + ((round * 7 + n) % 40) as usize];
        for round in 0..30u64 {
            for n in 0..rows {
                set(&i, "t", &format!("r{n:06}"), round * rows + n + 1, Some(&value(round, n)));
            }
            // Je Scherbe bleibt nach jedem Schreiben weniger als 4 KiB oder weniger als ein Viertel tot.
            // Ohne Neupacken wären es nach 30 Runden das Dreißigfache der lebenden Bytes.
            let live: usize = (0..rows).map(|n| cost(7, value(round, n).len())).sum();
            let (stored, _) = i.footprint();
            let allowed = (live + SHARDS * MIN_DEAD) * 4 / 3;
            assert!(stored <= allowed, "Runde {round}: {stored} Byte für {live} lebende");
            assert!(i.used() <= allowed + live, "Runde {round}: {} vorgemerkt für {live}", i.used());
        }
        for n in 0..rows {
            let k = format!("r{n:06}");
            assert_eq!(get(&i, "t", &k).unwrap(), value(29, n));
            assert!(i.reserve(cost(k.len(), 0), usize::MAX));
            i.apply("t", &k, 1_000_000 + n, None);
        }
        i.drop_tombstones("t", u64::MAX);
        assert_eq!((i.len(), i.used(), i.footprint()), (0, 0, (0, 0)));
    }

    /// Zeilen über einen Block hinaus, Schlüssel bis 255 Byte und Mandanten, die kommen und gehen, gegen ein
    /// Wörterbuch geprüft. Der Schlüssel ist immer das Paar.
    #[test]
    fn it_agrees_with_a_dictionary_under_churn() {
        use std::collections::HashMap;
        let (i, mut model) = (PointIndex::new(), HashMap::<(String, String), (u64, Option<Vec<u8>>)>::new());
        let mut z = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |n: u64| {
            z ^= z << 13;
            z ^= z >> 7;
            z ^= z << 17;
            z % n
        };
        let mut seq = 0;
        for step in 0..30_000 {
            let tenant = format!("t{}", next(12));
            let key = format!("{}{}", "k".repeat(next(3) as usize * 100), next(40));
            match next(10) {
                0 => {
                    let upto = seq.min(next(seq + 1));
                    i.drop_tombstones(&tenant, upto);
                    model.retain(|(t, _), (s, v)| *t != tenant || v.is_some() || *s > upto);
                }
                n => {
                    seq += 1;
                    let big = if n == 1 { 20_000 } else { 0 };
                    let value = (n > 2).then(|| vec![n as u8; (next(60) + big) as usize]);
                    // Auch Altes kommt vor: dann muss das Neuere bleiben.
                    let s = if next(8) == 0 { next(seq) } else { seq };
                    set(&i, &tenant, &key, s, value.as_deref());
                    let slot = model.entry((tenant, key)).or_insert((0, None));
                    if slot.0 <= s {
                        *slot = (s, value);
                    }
                }
            }
            if step % 1_500 == 0 {
                for ((t, k), (_, v)) in &model {
                    assert_eq!(get(&i, t, k).as_ref(), v.as_ref(), "{t}/{k}");
                }
                assert_eq!(i.len(), model.len());
                let mut live = 0;
                for t in (0..12).map(|n| format!("t{n}")) {
                    i.live(&t, |k, s, v| {
                        let m = &model[&(t.clone(), String::from_utf8(k.to_vec()).unwrap())];
                        assert_eq!((m.0, m.1.as_deref()), (s, Some(v)));
                        live += 1;
                    });
                }
                assert_eq!(live, model.values().filter(|(_, v)| v.is_some()).count());
            }
        }
        for t in (0..12).map(|n| format!("t{n}")) {
            i.drop_tombstones(&t, u64::MAX);
        }
        model.retain(|_, (_, v)| v.is_some());
        assert_eq!(i.len(), model.len());
        let mut left: Vec<_> = model.keys().cloned().collect();
        left.sort();
        for (t, k) in &left {
            let m = i.get(t, k, |_| ()).is_some();
            assert!(m, "{t}/{k}");
        }
        // Alles löschen: Vormerkung und Speicher gehen auf null zurück.
        for (t, k) in left {
            assert!(i.reserve(cost(k.len(), 0), usize::MAX));
            i.apply(&t, &k, u64::MAX, None);
        }
        for t in (0..12).map(|n| format!("t{n}")) {
            i.drop_tombstones(&t, u64::MAX);
        }
        assert_eq!((i.len(), i.used(), i.footprint()), (0, 0, (0, 0)));
    }

    /// Eine Nummer wird nie wieder vergeben: kommt ein Mandant nach dem Löschen zurück, bekommt er eine neue,
    /// und keine alte Zeile ist unter irgendeinem Namen noch zu erreichen.
    #[test]
    fn a_tenant_that_returns_gets_a_new_number_and_no_old_rows() {
        let i = PointIndex::new();
        set(&i, "a", "k", 1, Some(b"alt"));
        set(&i, "a", "k", 2, None);
        i.drop_tombstones("a", 2);
        set(&i, "b", "k", 3, Some(b"b"));
        set(&i, "a", "j", 4, Some(b"neu"));
        assert_eq!(get(&i, "a", "k"), None);
        assert_eq!(get(&i, "b", "k").unwrap(), b"b");
        assert_eq!(get(&i, "a", "j").unwrap(), b"neu");
        assert_eq!(i.len(), 2);
    }

    #[test]
    fn varints_round_trip_and_know_their_length() {
        for n in [0, 1, 127, 128, 16_383, 16_384, u64::from(u32::MAX), u64::MAX] {
            let (mut buf, mut at) = ([0u8; 10], 0);
            put_varint(&mut buf, &mut at, n);
            assert_eq!(at, varint_len(n), "{n}");
            assert_eq!(get_varint(&buf, &mut 0), n);
        }
    }
}
