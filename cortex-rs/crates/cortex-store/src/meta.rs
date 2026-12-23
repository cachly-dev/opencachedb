//! Metadaten in redb: bi-temporale Einträge und inhaltsadressierte Nutzlasten.
//!
//! Tabellen (alle Zahlen Little-Endian, wo redb sie nicht selbst kodiert):
//!
//! | Tabelle | Schlüssel | Wert |
//! |---|---|---|
//! | `entries` | `u64` Eintrags-ID (= Slab-Zeile) | 72-Byte-Satz, siehe [`EntryRecord`] |
//! | `entry_key` | `u64` ID | `&str` fachlicher Schlüssel |
//! | `current` | `&str` Schlüssel | `u64` ID der jüngsten Fassung |
//! | `history` | `&str` Schlüssel (Multimap) | `u64` alle Fassungen |
//! | `blobs` | `[u8; 32]` SHA-256 des Klartexts | Kennbyte (`0` roh, `1` Zstd) + Daten |
//! | `blob_refs` | `[u8; 32]` | `u64` Anzahl Einträge, die darauf zeigen |
//! | `state` | `&str` | `u64` (`rows`, `epoch`, `dim`, `chunk_rows`) |

use redb::{MultimapTableDefinition, TableDefinition};

use crate::slab::{get_i64, get_u32, get_u64};

pub const ENTRIES: TableDefinition<u64, &[u8]> = TableDefinition::new("entries");
pub const ENTRY_KEY: TableDefinition<u64, &str> = TableDefinition::new("entry_key");
pub const CURRENT: TableDefinition<&str, u64> = TableDefinition::new("current");
pub const HISTORY: MultimapTableDefinition<&str, u64> = MultimapTableDefinition::new("history");
pub const BLOBS: TableDefinition<[u8; 32], &[u8]> = TableDefinition::new("blobs");
pub const BLOB_REFS: TableDefinition<[u8; 32], u64> = TableDefinition::new("blob_refs");
pub const STATE: TableDefinition<&str, u64> = TableDefinition::new("state");

pub const K_ROWS: &str = "rows";
pub const K_EPOCH: &str = "epoch";
pub const K_DIM: &str = "dim";
pub const K_CHUNK_ROWS: &str = "chunk_rows";

/// Kein Nachfolger.
pub const NONE: u64 = u64::MAX;
/// Länge eines kodierten Satzes.
pub const RECORD_LEN: usize = 72;

/// Der feste Satz in `entries`.
///
/// | Offset | Typ | Feld |
/// |---:|---|---|
/// | 0 | i64 | `valid_from` (Gültigkeitszeit, inklusiv) |
/// | 8 | i64 | `valid_until` (exklusiv, `i64::MAX` = offen) |
/// | 16 | i64 | `recorded_at` (Transaktionszeit, vom Aufrufer) |
/// | 24 | u64 | `superseded_by` (`u64::MAX` = keiner) |
/// | 32 | [u8; 32] | SHA-256 der Nutzlast |
/// | 64 | u32 | Länge der Nutzlast unkomprimiert |
/// | 68 | u32 | reserviert (0) |
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EntryRecord {
    pub valid_from: i64,
    pub valid_until: i64,
    pub recorded_at: i64,
    pub superseded_by: u64,
    pub hash: [u8; 32],
    pub payload_len: u32,
}

impl EntryRecord {
    pub fn encode(&self) -> [u8; RECORD_LEN] {
        let mut b = [0u8; RECORD_LEN];
        b[0..8].copy_from_slice(&self.valid_from.to_le_bytes());
        b[8..16].copy_from_slice(&self.valid_until.to_le_bytes());
        b[16..24].copy_from_slice(&self.recorded_at.to_le_bytes());
        b[24..32].copy_from_slice(&self.superseded_by.to_le_bytes());
        b[32..64].copy_from_slice(&self.hash);
        b[64..68].copy_from_slice(&self.payload_len.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8]) -> Option<EntryRecord> {
        if b.len() != RECORD_LEN {
            return None;
        }
        let mut hash = [0u8; 32];
        hash.copy_from_slice(&b[32..64]);
        Some(EntryRecord {
            valid_from: get_i64(b, 0),
            valid_until: get_i64(b, 8),
            recorded_at: get_i64(b, 16),
            superseded_by: get_u64(b, 24),
            hash,
            payload_len: get_u32(b, 64),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_roundtrip() {
        let r = EntryRecord {
            valid_from: -5,
            valid_until: i64::MAX,
            recorded_at: 42,
            superseded_by: NONE,
            hash: [7; 32],
            payload_len: 99,
        };
        assert_eq!(EntryRecord::decode(&r.encode()), Some(r));
        assert_eq!(EntryRecord::decode(&[0; 3]), None);
    }
}
