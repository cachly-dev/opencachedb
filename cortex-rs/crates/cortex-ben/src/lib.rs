//! # cortex-ben: Reranking-Merkmale für die CPU (Forschungsprototyp)
//!
//! | Modul | Was es misst | Was es nicht sehen kann |
//! |---|---|---|
//! | [`cone`] | gerichtete Ordnung allgemein → speziell im Lorentz-Modell | alles, wenn die Radien nichts bedeuten |
//! | [`path`] | beste typisierte Belegkette, deren Kanten gleichzeitig gelten | Beleg aus mehreren Ketten |
//! | [`wasserstein`] | Verteilung der Token im besten Fenster | Reihenfolge im Fenster |
//! | [`levy`] | Reihenfolge und Rollen, ohne Parser | Passiv (gleicher Sinn, andere Reihenfolge) |
//! | [`pursuit`] | Beleg*menge* statt Einzelpunkte, unempfindlich gegen Kopien | nichts Neues, wenn ein Treffer genügt |
//! | [`bradley_terry`] | konvexe Mischung der Merkmale | Wechselwirkungen zwischen Merkmalen |
//!
//! [`levy`] und [`pursuit`] bilden zusammen Modul 4. Messwerte und Grenzen: `README.md`.
//! Nichts davon ist an die Engine angeschlossen.

#![forbid(unsafe_code)]

pub mod bradley_terry;
pub mod cone;
pub mod levy;
mod math;
pub mod path;
pub mod pursuit;
pub mod wasserstein;

pub use math::{dot, normalize, Rng};

/// Eingabe verletzt eine Vorbedingung; der Text sagt welche.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Invalid(pub &'static str);

impl std::fmt::Display for Invalid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for Invalid {}

pub(crate) fn ensure(ok: bool, why: &'static str) -> Result<(), Invalid> {
    if ok {
        Ok(())
    } else {
        Err(Invalid(why))
    }
}
