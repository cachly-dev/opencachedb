//! Der Index einer Scherbe. Genau ein Thread liest und schreibt ihn, deshalb gibt es weder Sperre noch Atomic.
//!
//! Tabelle mit offener Adressierung, 8 Byte je Platz: oben 32 Bit Hash, unten die Stelle der Zeile in 8-Byte-Schritten.
//! Der Platz folgt aus denselben 32 Bit Hash: Wachsen und Löschen müssen die Zeilen nicht anfassen. Die Zeilen
//! selbst stehen hintereinander in Blöcken zu 1 MiB.

use crate::row::{self, Hasher, Key, Row};

const CHUNK_BITS: u32 = 20;
const CHUNK: usize = 1 << CHUNK_BITS;
const EMPTY: u64 = u64::MAX;
/// So viele Zugriffe warten zugleich auf den Speicher. Ein Kern verfolgt ungefähr so viele Fehlgriffe nebeneinander.
pub(crate) const GROUP: usize = 16;
/// Erst ab so viel totem Platz lohnt neu packen.
const MIN_DEAD: usize = 1 << 20;
/// Höchste Zahl Blöcke: 32 Bit Stelle zu je 8 Byte sind 32 GiB. Der letzte bleibt frei, damit `EMPTY` nie vorkommt.
const MAX_CHUNKS: usize = (1 << (32 + 3 - CHUNK_BITS)) - 1;

fn padded(n: usize) -> usize {
    n.next_multiple_of(8)
}

#[derive(Debug)]
pub(crate) struct Index {
    slots: Vec<u64>,
    len: usize,
    chunks: Vec<Vec<u8>>,
    /// Bytes in `chunks`, tote eingeschlossen.
    stored: usize,
    dead: usize,
    walk: Option<Walk>,
}

/// Ein Rundgang durch die Tabelle, während sie sich weiter ändert. Er liefert jede Zeile, die während des ganzen
/// Rundgangs unverändert da war, mindestens einmal. Geänderte, neue und gelöschte liefert er in irgendeiner Fassung
/// oder gar nicht; die holt der Prüfpunkt aus dem WAL.
#[derive(Debug, Default)]
struct Walk {
    /// Nächster Platz.
    at: usize,
    /// Zeilen, die [`Index::remove`] von einem Platz dahinter auf einen davor gerückt hat.
    moved: Vec<u8>,
}

fn tag(hash: u64) -> u64 {
    hash >> 32
}

impl Index {
    pub fn new() -> Index {
        Index {
            slots: vec![EMPTY; 1024],
            len: 0,
            chunks: Vec::new(),
            stored: 0,
            dead: 0,
            walk: None,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// Belegter Speicher: Zeilen, tote eingeschlossen, und Tabelle.
    pub fn bytes(&self) -> usize {
        self.stored + self.slots.len() * 8
    }

    fn mask(&self) -> usize {
        self.slots.len() - 1
    }

    #[inline]
    fn at(&self, slot: u64) -> &[u8] {
        let at = slot as u32 as usize;
        let (c, o) = (at >> (CHUNK_BITS - 3), (at << 3) & (CHUNK - 1));
        &self.chunks[c][o..]
    }

    #[inline]
    fn row(&self, slot: u64) -> Row<'_> {
        row::parse(self.at(slot)).expect("Zeile im Index")
    }

    /// Holt den Platz in den Cache, bevor er gebraucht wird.
    #[inline]
    pub fn prefetch_slot(&self, hash: u64) {
        prefetch(&self.slots[tag(hash) as usize & self.mask()]);
    }

    /// Holt die Zeile in den Cache. Erst sinnvoll, wenn der Platz schon da ist.
    #[inline]
    pub fn prefetch_row(&self, hash: u64) {
        let slot = self.slots[tag(hash) as usize & self.mask()];
        if slot != EMPTY {
            if let Some(b) = self.at(slot).first() {
                prefetch(b);
            }
        }
    }

    #[inline]
    fn find(&self, hash: u64, key: Key<'_>) -> Option<usize> {
        let mask = self.mask();
        let mut i = tag(hash) as usize & mask;
        loop {
            let s = self.slots[i];
            if s == EMPTY {
                return None;
            }
            if s >> 32 == tag(hash) && self.row(s).key == key {
                return Some(i);
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    pub fn get(&self, hash: u64, key: Key<'_>) -> Option<&[u8]> {
        self.row(self.slots[self.find(hash, key)?]).value
    }

    fn append(&mut self, bytes: &[u8]) -> u64 {
        let n = padded(bytes.len());
        if self.chunks.last().is_none_or(|c| c.len() + n > CHUNK) {
            assert!(self.chunks.len() < MAX_CHUNKS, "Scherbe voll");
            self.chunks.push(Vec::with_capacity(CHUNK));
        }
        let c = self.chunks.len() - 1;
        let chunk = &mut self.chunks[c];
        let at = (c << CHUNK_BITS | chunk.len()) >> 3;
        chunk.extend_from_slice(bytes);
        chunk.resize(chunk.len() + n - bytes.len(), 0);
        self.stored += n;
        at as u64
    }

    /// Übernimmt eine Zeile, wie sie im WAL steht. Eine gelöschte verschwindet ganz.
    pub fn apply(&mut self, hash: u64, r: Row<'_>) {
        let found = self.find(hash, r.key);
        let Some(i) = found else {
            if r.value.is_some() {
                if (self.len + 1) * 10 > self.slots.len() * 7 {
                    self.grow();
                }
                let slot = tag(hash) << 32 | self.append(r.bytes);
                self.insert(slot);
                self.len += 1;
            }
            return;
        };
        let old = self.slots[i];
        let have = padded(self.row(old).bytes.len());
        let need = padded(r.bytes.len());
        if r.value.is_none() {
            self.dead += have;
            self.remove(i);
        } else if need == have {
            let at = old as u32 as usize;
            let (c, o) = (at >> (CHUNK_BITS - 3), (at << 3) & (CHUNK - 1));
            self.chunks[c][o..o + r.bytes.len()].copy_from_slice(r.bytes);
        } else {
            self.dead += have;
            self.slots[i] = tag(hash) << 32 | self.append(r.bytes);
        }
        if self.dead >= MIN_DEAD && self.dead * 4 >= self.stored {
            self.repack();
        }
    }

    fn insert(&mut self, slot: u64) {
        let mask = self.mask();
        let mut i = (slot >> 32) as usize & mask;
        while self.slots[i] != EMPTY {
            i = (i + 1) & mask;
        }
        self.slots[i] = slot;
    }

    /// Schließt die Lücke, indem spätere Plätze der Kette nachrücken. So gibt es keine Marken für Gelöschtes.
    fn remove(&mut self, mut hole: usize) {
        let mask = self.mask();
        let mut i = hole;
        loop {
            i = (i + 1) & mask;
            let s = self.slots[i];
            if s == EMPTY {
                break;
            }
            let home = (s >> 32) as usize & mask;
            // Nachrücken darf nur, wer dadurch nicht vor seinen eigentlichen Platz gerät.
            if (i.wrapping_sub(home) & mask) >= (i.wrapping_sub(hole) & mask) {
                if self.walk.as_ref().is_some_and(|w| hole < w.at && i >= w.at) {
                    let mut w = self.walk.take().unwrap_or_default();
                    w.moved.extend_from_slice(self.row(s).bytes);
                    self.walk = Some(w);
                }
                self.slots[hole] = s;
                hole = i;
            }
        }
        self.slots[hole] = EMPTY;
        self.len -= 1;
    }

    fn grow(&mut self) {
        let old = std::mem::take(&mut self.slots);
        self.slots = vec![EMPTY; old.len() * 2];
        // Alle Plätze sind neu. Doppelt gelieferte Zeilen schaden nicht.
        if let Some(w) = &mut self.walk {
            w.at = 0;
        }
        for s in old {
            if s != EMPTY {
                self.insert(s);
            }
        }
    }

    fn repack(&mut self) {
        let mut new = Index {
            slots: Vec::new(),
            len: 0,
            chunks: Vec::with_capacity(self.chunks.len()),
            stored: 0,
            dead: 0,
            walk: None,
        };
        for i in 0..self.slots.len() {
            let s = self.slots[i];
            if s != EMPTY {
                self.slots[i] = s >> 32 << 32 | new.append(self.row(s).bytes);
            }
        }
        self.chunks = new.chunks;
        self.stored = new.stored;
        self.dead = 0;
    }

    /// Alle lebenden Zeilen, ohne Ordnung.
    pub fn each(&self, mut f: impl FnMut(Row<'_>)) {
        for &s in self.slots.iter().filter(|s| **s != EMPTY) {
            f(self.row(s));
        }
    }

    pub fn begin_walk(&mut self) {
        self.walk = Some(Walk::default());
    }

    /// Kopiert die nächsten Zeilen nach `out` und gibt ihre Länge zurück; 0 heißt, der Rundgang ist zu Ende. `out` muss
    /// die längste Zeile fassen.
    pub fn fill(&mut self, out: &mut [u8]) -> usize {
        let Some(mut w) = self.walk.take() else {
            return 0;
        };
        let mut n = 0;
        let mut from = 0;
        while let Some(r) = row::parse(&w.moved[from..]).filter(|r| n + r.bytes.len() <= out.len()) {
            out[n..n + r.bytes.len()].copy_from_slice(r.bytes);
            n += r.bytes.len();
            from += r.bytes.len();
        }
        w.moved.drain(..from);
        while w.moved.is_empty() && w.at < self.slots.len() {
            let end = (w.at + GROUP).min(self.slots.len());
            for &s in self.slots[w.at..end].iter().filter(|s| **s != EMPTY) {
                if let Some(b) = self.at(s).first() {
                    prefetch(b);
                }
            }
            let mut full = false;
            while w.at < end {
                let s = self.slots[w.at];
                if s != EMPTY {
                    let b = self.row(s).bytes;
                    if n + b.len() > out.len() {
                        full = true;
                        break;
                    }
                    out[n..n + b.len()].copy_from_slice(b);
                    n += b.len();
                }
                w.at += 1;
            }
            if full {
                break;
            }
        }
        if n > 0 {
            self.walk = Some(w);
        }
        n
    }

    /// Übernimmt alle Zeilen in `body` der Reihe nach, je [`GROUP`] mit vorab geholtem Speicher.
    pub fn apply_all(&mut self, hasher: &Hasher, body: &[u8]) -> Option<()> {
        let mut group: [Option<(u64, Row<'_>)>; GROUP] = [None; GROUP];
        let mut n = 0;
        row::each(body, |r| {
            let hash = hasher.hash(r.key);
            self.prefetch_slot(hash);
            group[n] = Some((hash, r));
            n += 1;
            if n == GROUP {
                self.apply_group(&group);
                n = 0;
            }
        })?;
        self.apply_group(&group[..n]);
        Some(())
    }

    fn apply_group(&mut self, group: &[Option<(u64, Row<'_>)>]) {
        for (hash, _) in group.iter().flatten() {
            self.prefetch_row(*hash);
        }
        for (hash, r) in group.iter().flatten() {
            self.apply(*hash, *r);
        }
    }
}

#[inline]
fn prefetch<T>(p: &T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: nur ein Hinweis an den Prozessor, und die Adresse stammt von einer gültigen Referenz.
    unsafe {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        _mm_prefetch::<_MM_HINT_T0>(std::ptr::from_ref(p).cast());
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = p;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// Ein Rundgang, während sich die Tabelle ändert, und danach alle Änderungen seit seinem Beginn: das muss den
    /// letzten Stand ergeben. Lange Ketten und viele Löschungen lassen Zeilen über den Rundgang hinweg rücken.
    #[test]
    fn a_walk_during_changes_misses_no_untouched_row() {
        let h = Hasher([0x1234_5678_9abc_def1, 0xfeed_beef_0bad_cafd]);
        let (mut moved, mut grown) = (0, 0);
        for seed in 0..300u64 {
            let mut x = seed + 1;
            let mut rng = |n: u64| {
                x = x
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (x >> 33) % n
            };
            // Nur 512 verschiedene Anfangsplätze für bis zu 700 Zeilen: die Ketten werden lang.
            let hash = |k: Key<'_>| h.hash(k) & !(0xffff_fe00 << 32);
            let mut change = |i: u64, delete: u64| {
                let mut b = Vec::new();
                let id = format!("k{i}");
                let value = (rng(10) >= delete).then(|| vec![rng(256) as u8; rng(60) as usize]);
                row::push(&mut b, Key::new("t", &id).unwrap(), value.as_deref());
                b
            };
            let mut index = Index::new();
            let apply = |index: &mut Index, b: &[u8]| {
                let r = row::parse(b).unwrap();
                index.apply(hash(r.key), r);
            };
            for i in 0..700 {
                apply(&mut index, &change(i, 0));
            }
            index.begin_walk();
            let (mut copy, mut log, mut out) = (Vec::new(), Vec::new(), vec![0; 4096]);
            let before = index.slots.len();
            for step in 0u64.. {
                let n = index.fill(&mut out);
                if n == 0 {
                    break;
                }
                copy.extend_from_slice(&out[..n]);
                for k in 0..30 {
                    let new = seed % 3 == 0;
                    let i = if new {
                        700 + step * 30 + k
                    } else {
                        (step * 31 + k * 97 + seed) % 700
                    };
                    let b = change(i, if new { 0 } else { 8 });
                    apply(&mut index, &b);
                    log.push(b);
                }
                moved += index.walk.as_ref().map_or(0, |w| w.moved.len());
            }
            grown += usize::from(index.slots.len() > before);
            let mut again = Index::new();
            row::each(&copy, |r| again.apply(hash(r.key), r)).unwrap();
            log.iter().for_each(|b| apply(&mut again, b));
            let all = |i: &Index| {
                let mut m = BTreeMap::new();
                i.each(|r| assert!(m.insert(r.key.id.to_vec(), r.value.map(<[u8]>::to_vec)).is_none()));
                m
            };
            assert_eq!(all(&again), all(&index), "Lauf {seed}");
        }
        assert!(moved > 1000 && grown > 50, "{moved} {grown}");
    }

    /// Zufällige Änderungen gegen eine `BTreeMap`: Wachsen, Löschen mit Nachrücken, Ersetzen und Neupacken.
    #[test]
    fn it_behaves_like_a_map() {
        for bits in [0, 28] {
            // Mit `bits` = 28 stoßen fast alle Schlüssel zusammen: lange Ketten, auch über das Ende der Tabelle.
            let h = Hasher([0x1234_5678_9abc_def1, 0xfeed_beef_0bad_cafd]);
            let hash = |k: Key<'_>| {
                let x = h.hash(k);
                let same = if bits > 0 { 0xffff_fff0 << 32 } else { 0 };
                ((x >> 32 >> bits) << 32) | u64::from(x as u32) | same
            };
            let (mut index, mut want) = (Index::new(), BTreeMap::new());
            let (mut x, n) = (7u64, if bits == 0 { 400_000 } else { 20_000 });
            for _ in 0..n {
                x = x
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let id = format!("k{}", (x >> 40) % (n / 40));
                let key = Key::new("t", &id).unwrap();
                let value = (x >> 33 & 7 != 0).then(|| vec![x as u8; (x >> 20) as usize % 90]);
                let mut b = Vec::new();
                row::push(&mut b, key, value.as_deref());
                index.apply(hash(key), row::parse(&b).unwrap());
                match value {
                    Some(v) => drop(want.insert(id, v)),
                    None => drop(want.remove(&id)),
                }
            }
            assert_eq!(index.len(), want.len());
            for i in 0..n / 40 {
                let id = format!("k{i}");
                let key = Key::new("t", &id).unwrap();
                assert_eq!(index.get(hash(key), key), want.get(&id).map(|v| &v[..]));
                assert_eq!(index.get(hash(key), Key::new("u", &id).unwrap()), None);
            }
            let mut seen = 0;
            index.each(|r| {
                assert_eq!(
                    want.get(std::str::from_utf8(r.key.id).unwrap()).map(|v| &v[..]),
                    r.value
                );
                seen += 1;
            });
            assert_eq!(seen, want.len());
        }
    }
}
