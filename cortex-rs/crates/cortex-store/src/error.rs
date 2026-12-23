//! Fehlertypen. Jede Ablehnung eines Kopfes hat eine eigene Variante, damit
//! ein Aufrufer (und der Test) "kaputt" von "fremde Version" unterscheiden kann.

use std::fmt;
use std::io;
use std::path::PathBuf;

/// Alles, was beim Öffnen, Schreiben oder Lesen schiefgehen kann.
#[derive(Debug)]
pub enum StoreError {
    /// Fehler des Betriebssystems (Datei, mmap, Sperre).
    Io(io::Error),
    /// Fehler aus redb (Metadaten-Datenbank).
    Db(redb::Error),
    /// Die Slab-Datei beginnt nicht mit `CXSLAB01`.
    BadMagic,
    /// Die Slab-Datei hat eine Formatversion, die dieser Code nicht kennt.
    UnsupportedVersion(u32),
    /// Die Prüfsumme des Kopfes stimmt nicht: der Kopf ist beschädigt.
    HeaderChecksum,
    /// Die Datei ist kürzer, als Kopf und Metadaten verlangen.
    Truncated { expected: u64, actual: u64 },
    /// Die Geometrie im Kopf ist in sich widersprüchlich.
    Geometry(&'static str),
    /// Der Mandant wurde mit einer anderen Dimension angelegt.
    DimMismatch { stored: u32, requested: u32 },
    /// Unzulässiger Mandantenname.
    InvalidTenant,
    /// Kein echtes Verzeichnis oder keine normale Datei, etwa ein Link zu einem fremden Mandanten.
    Symlink(PathBuf),
    /// Ungültige Eingabe (z. B. falsche Vektorlänge, NaN, Zeitbereich).
    InvalidInput(&'static str),
    /// Ein anderer Prozess hält den Mandanten bereits offen.
    Locked,
    /// Daten widersprechen sich (Prüfung durch [`crate::Store::verify`]).
    Corrupt(String),
    /// Die abgeleitete Datei `vectors.rbq` ist unbrauchbar (wird ignoriert und neu gebaut).
    Index(&'static str),
    /// Ein Brain-Deskriptor oder die Deskriptor-Tabelle ist unbrauchbar.
    Descriptor(&'static str),
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StoreError::Io(e) => write!(f, "E/A-Fehler: {e}"),
            StoreError::Db(e) => write!(f, "redb: {e}"),
            StoreError::BadMagic => write!(f, "Slab-Datei: falsche Kennung (Magic)"),
            StoreError::UnsupportedVersion(v) => write!(f, "Slab-Datei: unbekannte Formatversion {v}"),
            StoreError::HeaderChecksum => write!(f, "Slab-Datei: Prüfsumme des Kopfes falsch"),
            StoreError::Truncated { expected, actual } => {
                write!(f, "Slab-Datei zu kurz: erwartet {expected} Bytes, vorhanden {actual}")
            }
            StoreError::Geometry(m) => write!(f, "Slab-Datei: Geometrie ungültig: {m}"),
            StoreError::DimMismatch { stored, requested } => {
                write!(f, "Dimension {requested} angefragt, gespeichert ist {stored}")
            }
            StoreError::InvalidTenant => write!(f, "unzulässiger Mandantenname"),
            StoreError::Symlink(p) => write!(f, "Link oder Sonderdatei: {}", p.display()),
            StoreError::InvalidInput(m) => write!(f, "ungültige Eingabe: {m}"),
            StoreError::Locked => write!(f, "Mandant ist bereits von einem anderen Prozess geöffnet"),
            StoreError::Corrupt(m) => write!(f, "inkonsistente Daten: {m}"),
            StoreError::Index(m) => write!(f, "RaBitQ-Datei: {m}"),
            StoreError::Descriptor(m) => write!(f, "Brain-Deskriptor: {m}"),
        }
    }
}

impl std::error::Error for StoreError {}

impl From<io::Error> for StoreError {
    fn from(e: io::Error) -> Self {
        StoreError::Io(e)
    }
}

macro_rules! from_redb {
    ($($t:ty),*) => {$(
        impl From<$t> for StoreError {
            fn from(e: $t) -> Self {
                StoreError::Db(e.into())
            }
        }
    )*};
}
from_redb!(
    redb::Error,
    redb::DatabaseError,
    redb::TransactionError,
    redb::TableError,
    redb::StorageError,
    redb::CommitError,
    redb::SetDurabilityError
);

/// Kurzform für Ergebnisse dieses Crates.
pub type Result<T> = std::result::Result<T, StoreError>;
