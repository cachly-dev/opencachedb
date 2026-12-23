//! Mitgeliefertes Grundmodell **Ben v1**, damit ein Brain ohne eigene Gewichte sofort ordnen kann.
//!
//! Gelernt nur auf Trainingsfragen oeffentlicher Datensaetze; Quellen, Pruefsummen, Messung und Grenzen
//! stehen in `modell/ben-v1.json`, der Weg dahin in `realbench/scripts/ben_v1.sh`. Es erwartet
//! [`N_FEATURES`] + [`N_FUSION`] Merkmale (Fassung "wort", ohne Encoder).

use crate::bilinear::Bilinear;
use crate::online::{Brains, OnlineError, OnlineParams};
use std::path::Path;
use std::sync::{Arc, OnceLock};

#[cfg(doc)]
use crate::{N_FEATURES, N_FUSION};

/// Kennung des mitgelieferten Modells.
pub const BEN: &str = "ben-v1";

static TEXT: &str = include_str!("../modell/ben-v1.txt");

/// Das mitgelieferte Grundmodell.
pub fn ben() -> Arc<Bilinear> {
    static MODEL: OnceLock<Arc<Bilinear>> = OnceLock::new();
    let load = || Arc::new(Bilinear::from_text(TEXT).expect("modell/ben-v1.txt ist im Test geprueft"));
    MODEL.get_or_init(load).clone()
}

/// Ein Grundmodell und seine Herkunft.
#[derive(Debug, Clone)]
pub struct Loaded {
    pub model: Arc<Bilinear>,
    /// `true`: es gab keine eigenen Gewichte, das hier ist [`ben`].
    pub builtin: bool,
}

/// Eigene Gewichte aus `path`, oder [`ben`], solange es dort **noch keine** gibt. Eine vorhandene, aber
/// kaputte oder unlesbare Datei ist ein Fehler: sie still zu ersetzen wuerde das Gelernte verstecken.
pub fn load_or_ben(path: Option<&Path>) -> Result<Loaded, String> {
    let Some(p) = path else {
        return Ok(Loaded {
            model: ben(),
            builtin: true,
        });
    };
    match std::fs::read_to_string(p) {
        Ok(t) => Ok(Loaded {
            model: Arc::new(Bilinear::from_text(&t).map_err(|e| format!("{}: {e}", p.display()))?),
            builtin: false,
        }),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Loaded {
            model: ben(),
            builtin: true,
        }),
        Err(e) => Err(format!("{}: {e}", p.display())),
    }
}

impl Brains {
    /// Alle Brains beginnen bei [`ben`]; jedes lernt seinen eigenen Zusatz dazu.
    pub fn with_ben(params: OnlineParams) -> Result<Self, OnlineError> {
        Self::new(ben(), params)
    }
}
