//! Lesestand eines Mandanten, der den Schreiber nicht aufhält.
//!
//! [`Store::apply`](crate::Store::apply) braucht `&mut Store`; wer über `&Store` alle Einträge
//! liest, sperrt so lange den Schreiber aus. [`StoreSnapshot`] besitzt stattdessen eine eigene
//! redb-Lesetransaktion (MVCC): er lässt sich in einen anderen Thread geben, während der
//! Speicher weiter sucht und schreibt, und sieht unverändert den Stand seiner Entstehung.
//!
//! Solange ein Lesestand lebt, kann redb alte Seiten nicht wiederverwenden (`meta.redb` wächst
//! bei Schreiblast). Also: zügig lesen, dann fallen lassen. Schließt der Speicher vorher, endet
//! das Lesen mit einem Fehler, nie mit einem unvollständigen Ergebnis.

use std::fmt;
use std::path::{Path, PathBuf};

use redb::{ReadTransaction, ReadableTable};

use crate::error::{Result, StoreError};
use crate::meta::{EntryRecord, BLOBS, ENTRIES, ENTRY_KEY, K_EPOCH, K_ROWS, STATE};
use crate::store::{decompress, to_entry, Entry};

/// Unveränderlicher Stand aller Einträge samt Nutzlasten, siehe Modul-Doku.
pub struct StoreSnapshot {
    dir: PathBuf,
    tx: ReadTransaction,
    rows: u64,
    epoch: u64,
}

impl fmt::Debug for StoreSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StoreSnapshot")
            .field("dir", &self.dir)
            .field("rows", &self.rows)
            .field("epoch", &self.epoch)
            .finish_non_exhaustive()
    }
}

impl StoreSnapshot {
    pub(crate) fn new(dir: &Path, tx: ReadTransaction) -> Result<StoreSnapshot> {
        let (rows, epoch) = {
            let s = tx.open_table(STATE)?;
            let get = |k: &str| -> Result<u64> {
                s.get(k)?
                    .map(|v| v.value())
                    .ok_or_else(|| StoreError::Corrupt(format!("state.{k} fehlt")))
            };
            (get(K_ROWS)?, get(K_EPOCH)?)
        };
        Ok(StoreSnapshot {
            dir: dir.to_owned(),
            tx,
            rows,
            epoch,
        })
    }

    /// Verzeichnis des Mandanten.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Anzahl Einträge (alle Fassungen).
    pub fn len(&self) -> u64 {
        self.rows
    }

    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    /// Zahl der Batches, die dieser Stand enthält.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Ruft `f` für jeden Eintrag mit entpackter Nutzlast auf, aufsteigend nach ID. Hält immer
    /// nur eine Nutzlast im Speicher; der erste Fehler bricht ab.
    pub fn for_each<E: From<StoreError>>(
        &self,
        mut f: impl FnMut(Entry, Vec<u8>) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        let entries = self.tx.open_table(ENTRIES).map_err(StoreError::from)?;
        let keys = self.tx.open_table(ENTRY_KEY).map_err(StoreError::from)?;
        let blobs = self.tx.open_table(BLOBS).map_err(StoreError::from)?;
        for item in entries.iter().map_err(StoreError::from)? {
            let (id, rec) = item.map_err(StoreError::from)?;
            let id = id.value();
            let rec = EntryRecord::decode(rec.value()).ok_or_else(|| StoreError::Corrupt("Satzlänge".into()))?;
            let key = keys
                .get(id)
                .map_err(StoreError::from)?
                .ok_or_else(|| StoreError::Corrupt(format!("Schlüssel zu {id} fehlt")))?;
            let blob = blobs
                .get(rec.hash)
                .map_err(StoreError::from)?
                .ok_or_else(|| StoreError::Corrupt(format!("Blob zu {id} fehlt")))?;
            let payload = decompress(blob.value(), rec.payload_len)?;
            f(to_entry(id, key.value().to_owned(), rec), payload)?;
        }
        Ok(())
    }
}
