//! Ruhende Brains: ein 512-Byte-Deskriptor je Brain statt eines offenen Mandanten.
//!
//! Die Tabelle `.brains.cxd` liegt im Wurzelverzeichnis (Mandantennamen dürfen nicht mit
//! `.` beginnen, der Name ist also frei) und ist per mmap eingeblendet. Im Heap bleibt nur
//! ein Suchindex aus `u32`-Slotnummern.
//!
//! Die Tabelle ist **abgeleitet**: die Wahrheit steht in den Mandantenverzeichnissen. Ein
//! abgerissener oder beschädigter Slot fällt durch seine CRC-32 auf, wird beim Öffnen
//! verworfen und von [`BrainTable::recover`] aus dem Slab-Kopf neu geschrieben. Aufwachen
//! ([`BrainTable::wake`]) hängt nie vom Deskriptor ab.
//!
//! # Deskriptor v1 (Little-Endian, 512 Byte)
//!
//! | Offset | Typ | Feld |
//! |---:|---|---|
//! | 0 | `[u8; 4]` | Kennung `CXBD` |
//! | 4 | u16 | Version = 1 |
//! | 6 | u8 | reserviert (0) |
//! | 7 | u8 | Länge des Namens (1..=128) |
//! | 8 | `[u8; 128]` | Mandantenname, Rest 0 |
//! | 136 | u32 | `dim` |
//! | 140 | u32 | `chunk_rows` |
//! | 144 | u64 | Zeilen |
//! | 152 | u64 | redb-Epoche |
//! | 160 | u64 | Bytes `vectors.slab` |
//! | 168 | u64 | Bytes `meta.redb` |
//! | 176 | u64 | Bytes `vectors.rbq` (0 = keiner) |
//! | 184 | i64 | letzte Nutzung (vom Aufrufer, 0 = unbekannt) |
//! | 192..508 | – | reserviert (0) |
//! | 508 | u32 | CRC-32 über Bytes 0..508 |

use std::fs::{File, OpenOptions};
use std::hash::{BuildHasher, RandomState};
use std::path::{Path, PathBuf};

use memmap2::MmapMut;

use crate::crc32::crc32;
use crate::error::{Result, StoreError};
use crate::slab::{self, get_i64, get_u32, get_u64, put_u32, put_u64, STATE_CLEAN};
use crate::store::{own_dir, regular, tenant_dir, Options, Store, META_FILE, RABITQ_FILE, SLAB_FILE};

/// Größe eines Deskriptors: ein klassischer Plattensektor.
pub const DESCRIPTOR_LEN: usize = 512;
/// Dateiname der Tabelle im Wurzelverzeichnis.
pub const TABLE_FILE: &str = ".brains.cxd";

const SLOT_MAGIC: [u8; 4] = *b"CXBD";
const SLOT_VERSION: u16 = 1;
const NAME_AT: usize = 8;
const NAME_MAX: usize = 128;
const CRC_AT: usize = DESCRIPTOR_LEN - 4;

const TABLE_MAGIC: [u8; 8] = *b"CXBRNT01";
const TABLE_HEAD: usize = 4096;
/// Die Datei wächst in Schritten von 1024 Slots (512 KiB).
const GROW: usize = 1024;

/// Alles, was über ein ruhendes Brain im Speicher bleiben muss.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BrainDescriptor {
    pub tenant: String,
    pub dim: u32,
    pub chunk_rows: u32,
    pub rows: u64,
    pub epoch: u64,
    pub slab_bytes: u64,
    pub meta_bytes: u64,
    pub rabitq_bytes: u64,
    pub last_used: i64,
}

impl BrainDescriptor {
    /// Liest die Angaben aus dem Mandantenverzeichnis. War das Brain nicht sauber
    /// geschlossen, wird es dafür einmal geöffnet und dabei repariert.
    pub fn from_dir(root: &Path, tenant: &str) -> Result<BrainDescriptor> {
        let dir = own_dir(root, tenant)?;
        let slab_path = dir.join(SLAB_FILE);
        let mut h = slab::read_header(&slab_path)?;
        if h.state != STATE_CLEAN {
            Store::open(&dir, Options::new(h.geo.dim))?.close()?;
            h = slab::read_header(&slab_path)?;
        }
        let size = |name: &str| std::fs::metadata(dir.join(name)).map(|m| m.len());
        Ok(BrainDescriptor {
            tenant: tenant.to_owned(),
            dim: h.geo.dim,
            chunk_rows: h.geo.chunk_rows,
            rows: h.rows,
            epoch: h.epoch,
            slab_bytes: size(SLAB_FILE)?,
            meta_bytes: size(META_FILE)?,
            rabitq_bytes: size(RABITQ_FILE).unwrap_or(0),
            last_used: 0,
        })
    }

    /// Obergrenze des Seitencaches, den dieses Brain wach belegen kann.
    pub fn mapped_bytes(&self) -> u64 {
        self.slab_bytes
            .saturating_add(self.meta_bytes)
            .saturating_add(self.rabitq_bytes)
    }

    pub fn encode(&self) -> Result<[u8; DESCRIPTOR_LEN]> {
        tenant_dir(Path::new(""), &self.tenant)?;
        let mut b = [0u8; DESCRIPTOR_LEN];
        b[..4].copy_from_slice(&SLOT_MAGIC);
        b[4..6].copy_from_slice(&SLOT_VERSION.to_le_bytes());
        b[7] = self.tenant.len() as u8;
        b[NAME_AT..NAME_AT + self.tenant.len()].copy_from_slice(self.tenant.as_bytes());
        put_u32(&mut b, 136, self.dim);
        put_u32(&mut b, 140, self.chunk_rows);
        put_u64(&mut b, 144, self.rows);
        put_u64(&mut b, 152, self.epoch);
        put_u64(&mut b, 160, self.slab_bytes);
        put_u64(&mut b, 168, self.meta_bytes);
        put_u64(&mut b, 176, self.rabitq_bytes);
        put_u64(&mut b, 184, self.last_used as u64);
        let c = crc32(&b[..CRC_AT]);
        put_u32(&mut b, CRC_AT, c);
        Ok(b)
    }

    /// Prüft und dekodiert; beliebige Bytes ergeben einen Fehler, nie einen Panic.
    pub fn decode(b: &[u8]) -> Result<BrainDescriptor> {
        let bad = |m| Err(StoreError::Descriptor(m));
        if b.len() != DESCRIPTOR_LEN {
            return bad("Länge ist nicht 512 Byte");
        }
        if b[..4] != SLOT_MAGIC {
            return bad("Kennung");
        }
        if get_u32(b, CRC_AT) != crc32(&b[..CRC_AT]) {
            return bad("Prüfsumme");
        }
        if b[4..6] != SLOT_VERSION.to_le_bytes() {
            return bad("Version");
        }
        let Some(tenant) = slot_name(b).and_then(|n| std::str::from_utf8(n).ok()) else {
            return bad("Name");
        };
        if tenant_dir(Path::new(""), tenant).is_err() {
            return bad("Name");
        }
        Ok(BrainDescriptor {
            tenant: tenant.to_owned(),
            dim: get_u32(b, 136),
            chunk_rows: get_u32(b, 140),
            rows: get_u64(b, 144),
            epoch: get_u64(b, 152),
            slab_bytes: get_u64(b, 160),
            meta_bytes: get_u64(b, 168),
            rabitq_bytes: get_u64(b, 176),
            last_used: get_i64(b, 184),
        })
    }
}

/// Der Name eines Slots ohne weitere Prüfung.
fn slot_name(slot: &[u8]) -> Option<&[u8]> {
    let n = usize::from(slot[7]);
    (1..=NAME_MAX).contains(&n).then(|| &slot[NAME_AT..NAME_AT + n])
}

/// Was beim Öffnen und Wiederherstellen gefunden wurde.
#[derive(Debug, Default)]
pub struct RecoveryReport {
    /// Kopf der Tabelle war unbrauchbar, die Tabelle wurde neu angelegt.
    pub table_reset: bool,
    /// Slots mit falscher Prüfsumme oder doppeltem Namen (verworfen).
    pub bad_slots: usize,
    /// Deskriptoren, die fehlten oder nicht mehr zum Verzeichnis passten (neu geschrieben).
    pub rebuilt: usize,
    /// Deskriptoren ohne Mandantenverzeichnis (entfernt).
    pub orphans: usize,
    /// Brains, die gerade offen sind (Deskriptor entsteht beim nächsten Ruhen).
    pub busy: usize,
    /// Brains, deren Dateien selbst beschädigt sind.
    pub failed: Vec<(String, StoreError)>,
}

/// Suchindex: offene Adressierung über Slotnummern, die Namen stehen im mmap.
struct Lookup {
    table: Vec<u32>,
    /// Belegte Plätze einschließlich Grabsteinen.
    used: usize,
    hasher: RandomState,
}

const EMPTY: u32 = u32::MAX;
const TOMB: u32 = u32::MAX - 1;

impl Lookup {
    fn start(&self, name: &[u8]) -> usize {
        self.hasher.hash_one(name) as usize
    }
}

/// Die Tabelle aller ruhenden Brains unter einem Wurzelverzeichnis.
pub struct BrainTable {
    root: PathBuf,
    file: File,
    map: MmapMut,
    lookup: Lookup,
    free: Vec<u32>,
    len: usize,
}

impl BrainTable {
    /// Öffnet (oder legt an) die Tabelle unter `root` und verwirft beschädigte Slots.
    pub fn open(root: &Path) -> Result<(BrainTable, RecoveryReport)> {
        std::fs::create_dir_all(root)?;
        let path = root.join(TABLE_FILE);
        regular(&path)?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)?;
        slab::lock(&file)?;
        let mut report = RecoveryReport::default();
        let len = file.metadata()?.len();
        let head = table_head();
        let mut map = None;
        if len >= TABLE_HEAD as u64 {
            let m = slab::map_file(&file)?;
            if m[..head.len()] == head {
                map = Some(m);
            }
        }
        let map = match map {
            Some(m) => m,
            None => {
                // Neu oder Kopf beschädigt. Nichts ist eingeblendet, Kürzen ist also gefahrlos.
                report.table_reset = len > 0;
                file.set_len(0)?;
                file.set_len(TABLE_HEAD as u64)?;
                let mut m = slab::map_file(&file)?;
                m[..head.len()].copy_from_slice(&head);
                m.flush()?;
                m
            }
        };
        let mut t = BrainTable {
            root: root.to_owned(),
            file,
            map,
            lookup: Lookup {
                table: vec![EMPTY; 64],
                used: 0,
                hasher: RandomState::new(),
            },
            free: Vec::new(),
            len: 0,
        };
        report.bad_slots = t.scan();
        Ok((t, report))
    }

    fn capacity(&self) -> usize {
        self.map.len().saturating_sub(TABLE_HEAD) / DESCRIPTOR_LEN
    }

    fn slot(&self, i: u32) -> &[u8] {
        let at = TABLE_HEAD + i as usize * DESCRIPTOR_LEN;
        &self.map[at..at + DESCRIPTOR_LEN]
    }

    fn slot_mut(&mut self, i: u32) -> &mut [u8] {
        let at = TABLE_HEAD + i as usize * DESCRIPTOR_LEN;
        &mut self.map[at..at + DESCRIPTOR_LEN]
    }

    /// Prüft jeden Slot; liefert die Zahl der verworfenen.
    fn scan(&mut self) -> usize {
        let mut bad = 0;
        for i in 0..self.capacity() as u32 {
            if self.slot(i).iter().all(|&b| b == 0) {
                self.free.push(i);
                continue;
            }
            match BrainDescriptor::decode(self.slot(i)) {
                Ok(d) if self.find(&d.tenant).is_none() => {
                    self.insert_lookup(d.tenant.as_bytes(), i);
                    self.len += 1;
                }
                _ => {
                    self.slot_mut(i).fill(0);
                    self.free.push(i);
                    bad += 1;
                }
            }
        }
        bad
    }

    /// (Platz im Suchindex, Slot)
    fn find(&self, tenant: &str) -> Option<(usize, u32)> {
        let mask = self.lookup.table.len() - 1;
        let mut p = self.lookup.start(tenant.as_bytes()) & mask;
        loop {
            match self.lookup.table[p] {
                EMPTY => return None,
                TOMB => {}
                i if slot_name(self.slot(i)) == Some(tenant.as_bytes()) => return Some((p, i)),
                _ => {}
            }
            p = (p + 1) & mask;
        }
    }

    fn insert_lookup(&mut self, name: &[u8], slot: u32) {
        // Höchstens halb voll: `find` trifft immer auf EMPTY.
        if 2 * (self.lookup.used + 1) > self.lookup.table.len() {
            let live: Vec<u32> = self.lookup.table.iter().copied().filter(|&i| i < TOMB).collect();
            let size = (4 * (live.len() + 1)).next_power_of_two().max(64);
            self.lookup.table = vec![EMPTY; size];
            self.lookup.used = live.len();
            for i in live {
                // Ein zur Laufzeit beschädigter Name bleibt unauffindbar; `recover` ersetzt ihn.
                let p = self.lookup.start(slot_name(self.slot(i)).unwrap_or_default());
                self.place(p, i);
            }
        }
        let p = self.lookup.start(name);
        self.place(p, slot);
        self.lookup.used += 1;
    }

    fn place(&mut self, start: usize, slot: u32) {
        let mask = self.lookup.table.len() - 1;
        let mut p = start & mask;
        while self.lookup.table[p] != EMPTY {
            p = (p + 1) & mask;
        }
        self.lookup.table[p] = slot;
    }

    /// Anzahl Deskriptoren.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Deskriptor von `tenant`; die Prüfsumme wird bei jedem Lesen geprüft.
    pub fn get(&self, tenant: &str) -> Result<Option<BrainDescriptor>> {
        self.find(tenant)
            .map(|(_, i)| BrainDescriptor::decode(self.slot(i)))
            .transpose()
    }

    /// Alle lesbaren Deskriptoren.
    pub fn iter(&self) -> impl Iterator<Item = BrainDescriptor> + '_ {
        (0..self.capacity() as u32).filter_map(|i| BrainDescriptor::decode(self.slot(i)).ok())
    }

    /// Schreibt oder ersetzt einen Deskriptor.
    pub fn put(&mut self, d: &BrainDescriptor) -> Result<()> {
        let bytes = d.encode()?;
        if let Some((_, i)) = self.find(&d.tenant) {
            self.slot_mut(i).copy_from_slice(&bytes);
            return Ok(());
        }
        if self.free.is_empty() {
            self.grow()?;
        }
        let i = self.free.pop().ok_or(StoreError::Descriptor("Tabelle ist voll"))?;
        self.slot_mut(i).copy_from_slice(&bytes);
        self.insert_lookup(d.tenant.as_bytes(), i);
        self.len += 1;
        Ok(())
    }

    fn grow(&mut self) -> Result<()> {
        let old = self.capacity();
        let new = old + GROW;
        if new >= TOMB as usize {
            return Err(StoreError::Descriptor("Tabelle ist voll"));
        }
        self.file.set_len((TABLE_HEAD + new * DESCRIPTOR_LEN) as u64)?;
        // Vergrößern lässt die alte Abbildung gültig; schlägt das Einblenden fehl, gilt sie weiter.
        self.map = slab::map_file(&self.file)?;
        self.free.extend((old as u32..new as u32).rev());
        Ok(())
    }

    /// Entfernt den Deskriptor von `tenant` (nicht das Brain selbst).
    pub fn remove(&mut self, tenant: &str) -> bool {
        let Some((p, i)) = self.find(tenant) else { return false };
        self.lookup.table[p] = TOMB;
        self.slot_mut(i).fill(0);
        self.free.push(i);
        self.len -= 1;
        true
    }

    /// Legt ein Brain schlafen: Index ergänzen, sauber schließen, Deskriptor schreiben.
    ///
    /// Scheitert der (abgeleitete) Index, ruht das Brain trotzdem; die Suche läuft dann
    /// über int8, bis ein späterer Bau gelingt.
    pub fn rest(&mut self, store: Store, last_used: i64) -> Result<BrainDescriptor> {
        let mut store = store;
        let tenant = store
            .dir()
            .strip_prefix(&self.root)
            .ok()
            .and_then(Path::to_str)
            .ok_or(StoreError::InvalidTenant)?
            .to_owned();
        tenant_dir(&self.root, &tenant)?;
        if store.rabitq_rows() < store.len() {
            let _ = store.build_rabitq();
        }
        store.close()?;
        let mut d = BrainDescriptor::from_dir(&self.root, &tenant)?;
        d.last_used = last_used;
        self.put(&d)?;
        Ok(d)
    }

    /// Weckt ein Brain. Die Dimension kommt aus dem Slab-Kopf, nicht aus dem Deskriptor:
    /// ein beschädigter Deskriptor kann das Aufwachen nicht verhindern.
    pub fn wake(&self, tenant: &str) -> Result<Store> {
        let dir = own_dir(&self.root, tenant)?;
        let dim = slab::read_header(&dir.join(SLAB_FILE))?.geo.dim;
        Store::open(&dir, Options::new(dim))
    }

    /// Gleicht die Tabelle mit den Mandantenverzeichnissen ab: fehlende und veraltete
    /// Deskriptoren neu schreiben, verwaiste entfernen. Ein beschädigtes Brain hält die
    /// anderen nicht auf.
    pub fn recover(&mut self) -> Result<RecoveryReport> {
        let mut report = RecoveryReport::default();
        for i in 0..self.capacity() as u32 {
            // Seit dem Öffnen beschädigte Slots; ihr Name ist nicht verlässlich.
            let s = self.slot(i);
            if s.iter().any(|&b| b != 0) && BrainDescriptor::decode(s).is_err() {
                if let Some(p) = self.lookup.table.iter().position(|&x| x == i) {
                    self.lookup.table[p] = TOMB;
                    self.len -= 1;
                }
                self.slot_mut(i).fill(0);
                self.free.push(i);
                report.bad_slots += 1;
            }
        }
        for item in std::fs::read_dir(&self.root)? {
            let name = item?.file_name();
            let Some(tenant) = name.to_str() else { continue };
            let Ok(dir) = tenant_dir(&self.root, tenant) else {
                continue;
            };
            if !dir.join(SLAB_FILE).is_file() {
                continue;
            }
            match BrainDescriptor::from_dir(&self.root, tenant) {
                Ok(mut d) => {
                    let old = self.get(tenant).ok().flatten();
                    d.last_used = old.as_ref().map_or(0, |o| o.last_used);
                    if old.as_ref() != Some(&d) {
                        self.put(&d)?;
                        report.rebuilt += 1;
                    }
                }
                Err(StoreError::Locked) => report.busy += 1,
                Err(e) => report.failed.push((tenant.to_owned(), e)),
            }
        }
        let gone: Vec<String> = self
            .iter()
            .map(|d| d.tenant)
            .filter(|t| !self.root.join(t).join(SLAB_FILE).is_file())
            .collect();
        for t in &gone {
            self.remove(t);
        }
        report.orphans = gone.len();
        self.sync()?;
        Ok(report)
    }

    /// Erzwingt die Tabelle auf den Datenträger.
    pub fn sync(&self) -> Result<()> {
        self.map.flush()?;
        self.file.sync_data()?;
        Ok(())
    }

    /// Eigener Heap (Suchindex + Freiliste).
    pub fn heap_bytes(&self) -> usize {
        (self.lookup.table.capacity() + self.free.capacity()) * 4
    }

    /// Bytes der Datei: gehören dem Seitencache, nicht dem Heap.
    pub fn mapped_bytes(&self) -> usize {
        self.map.len()
    }
}

/// Kopf der Tabelle: Kennung, Slotgröße, CRC-32.
fn table_head() -> [u8; 16] {
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&TABLE_MAGIC);
    put_u32(&mut b, 8, DESCRIPTOR_LEN as u32);
    let c = crc32(&b[..12]);
    put_u32(&mut b, 12, c);
    b
}

impl std::fmt::Debug for BrainTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BrainTable")
            .field("root", &self.root)
            .field("len", &self.len)
            .field("capacity", &self.capacity())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> BrainDescriptor {
        BrainDescriptor {
            tenant: "inst-42".into(),
            dim: 384,
            chunk_rows: 4096,
            rows: 84_000,
            epoch: 21,
            slab_bytes: 1,
            meta_bytes: 2,
            rabitq_bytes: 3,
            last_used: -7,
        }
    }

    #[test]
    fn roundtrip_and_longest_name_fit_in_512_bytes() {
        let mut d = sample();
        assert_eq!(BrainDescriptor::decode(&d.encode().unwrap()).unwrap(), d);
        d.tenant = "x".repeat(128);
        assert_eq!(BrainDescriptor::decode(&d.encode().unwrap()).unwrap(), d);
        d.tenant.push('x');
        assert!(d.encode().is_err());
        assert_eq!(70_000 * DESCRIPTOR_LEN, 35_840_000);
    }

    #[test]
    fn every_bit_flip_and_every_length_is_an_error() {
        let good = sample().encode().unwrap();
        for bit in 0..DESCRIPTOR_LEN * 8 {
            let mut b = good;
            b[bit / 8] ^= 1 << (bit % 8);
            assert!(BrainDescriptor::decode(&b).is_err(), "Bit {bit}");
        }
        for n in 0..DESCRIPTOR_LEN {
            assert!(BrainDescriptor::decode(&good[..n]).is_err());
        }
    }

    #[test]
    fn valid_checksum_over_nonsense_is_still_checked() {
        for (at, v) in [(7usize, 0u8), (7, 129), (8, b'.'), (8, b'/'), (8, 0xff), (4, 2)] {
            let mut b = sample().encode().unwrap();
            b[at] = v;
            let c = crc32(&b[..CRC_AT]);
            put_u32(&mut b, CRC_AT, c);
            assert!(BrainDescriptor::decode(&b).is_err(), "Byte {at} = {v}");
        }
    }
}
