//! **Experiment.** openCacheDB mit einem Thread je Kern. Kein Teil des Produkts, kein festes Dateiformat.
//!
//! ```text
//! Kern 0                      Kern 1
//! ├ Shard: Index, WAL-Datei   ├ Shard: Index, WAL-Datei        nichts davon ist geteilt
//! └ Mesh ── SPSC-Ring, je Paket ein Zeiger ──┘                 der einzige Weg zwischen zwei Kernen
//! ```
//!
//! * [`Shard`]: Schlüssel, Werte und WAL eines Kerns. Kein Mutex, kein Atomic; der Typ ist nicht `Sync`.
//! * [`Mesh`]: ein Thread je Kern, der fremde Schlüssel paketweise an ihren Kern schickt.
//! * [`packed`]: Spalten in gepackten Blöcken, gefiltert und summiert in den Registern.
//!
//! Alles steht hinter dem Feature `experimental-ocdb-100x` und gibt es nur unter Linux. Messwerte und Grenzen:
//! `bench/experimental-ocdb-100x/REPORT.md`.

#![cfg(all(feature = "experimental-ocdb-100x", target_os = "linux"))]
#![warn(missing_debug_implementations)]
#![deny(unsafe_op_in_unsafe_fn)]

mod events;
mod frame;
mod index;
mod io;
mod mesh;
pub mod packed;
mod row;
mod shard;
mod spsc;

use std::fmt;
use std::path::PathBuf;

pub use events::Events;
pub use io::{probe, Backend, Probe};
pub use mesh::{Core, Mesh, Outbox, Reply};
pub use opencachedb_hot::{decode_event, encode_event};
pub use row::{Key, MAX_NAME, MAX_VALUE};
pub use shard::{Config, Engine, Lsn, Shard, Stats};

#[derive(Debug)]
pub enum Error {
    /// Mandant oder Schlüssel leer oder länger als [`MAX_NAME`], oder der Wert länger als [`MAX_VALUE`].
    Invalid,
    /// Alle Schreibpuffer sind unterwegs. Erst [`Shard::poll`], dann noch einmal. Geschrieben wurde nichts.
    Busy,
    /// `max_index_bytes` der Scherbe ist erreicht. Geschrieben wurde nichts.
    Full,
    /// Ein Schreiben ist gescheitert. Lesen geht weiter, Schreiben erst nach neuem Öffnen.
    Failed,
    /// Ein anderer Prozess hat das Ziel geöffnet.
    Locked,
    /// Bestätigtes ist beschädigt. Geändert wurde nichts.
    Corrupt(PathBuf),
    Io(std::io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid => write!(f, "Mandant, Schlüssel oder Wert unzulässig"),
            Self::Busy => write!(f, "alle Schreibpuffer sind unterwegs"),
            Self::Full => write!(f, "Speicherbudget der Scherbe erschöpft"),
            Self::Failed => write!(f, "WAL nicht beschreibbar, bitte neu öffnen"),
            Self::Locked => write!(f, "ein anderer Prozess hat das Ziel geöffnet"),
            Self::Corrupt(p) => write!(f, "beschädigte Datei: {}", p.display()),
            Self::Io(e) => write!(f, "E/A-Fehler: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
