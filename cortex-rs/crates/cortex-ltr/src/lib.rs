//! cortex-ltr: Reranking ohne Transformer.
//!
//! 1. [`features`]: 32 Merkmale je Kandidat, aus vorab zerlegten Einheiten (kein Text zur Abfragezeit
//!    ausser der Frage selbst).
//! 2. [`gbdt`]: LambdaMART. Inferenz sind nur Vergleiche und Additionen, also bitgleich.
//! 3. [`bilinear`]: s(z) = w.z + z'Mz mit M vom Rang 4, 288 Gewichte bei 32 Merkmalen.
//! 4. [`calibrate`]: aus Punkten werden Wahrscheinlichkeiten in [0, 1] (Platt oder isotonisch).
//! 5. [`cascade`]: rechnet die teuren Merkmale nur, wenn der billige Durchgang keinen klaren Ersten hat.
//! 6. [`cover`]: Auswahl unter einem Byte-Budget, monoton submodular, mit Lazy Greedy.
//! 7. [`fusion`]: 15 Zusatzmerkmale aus `cortex-ben` und den Vektoren eines kleinen Encoders, dazu drei
//!    Gespraechssignale (`Corpus::dialog`: Sitzungsabstand, Sprecher, Eigennamen) als eigener Block.
//! 8. [`online`]: je Brain ein begrenzter Zusatz zum eingefrorenen Grundmodell, aus Rueckmeldungen gelernt.
//! 9. [`qcache`]: LRU-Speicher fuer Anfrage-Vektoren, je Mandant getrennt und begrenzt.
//! 10. [`standard`]: das mitgelieferte Grundmodell Ben v1 fuer Brains ohne eigene Gewichte.
//! 11. [`Corpus::ben`]: der Betriebsweg von Ben v2.0, 42 Merkmale ohne Tokenvektoren.
//! 12. [`distill`]: weiche Ziele aus Lehrerpunkten.
//! 13. [`multivec`]: 1-Bit-Teilvektoren mit MaxSim, wahlweise, ohne messbaren Gewinn.
//! 14. [`Corpus::retrieve`]: BM25+ ueber den Bestand, fuer Einbettungen ohne eigene Abrufschicht.
//!
//! Forschungsstand, nicht an `cortex-engine` angeschlossen. Messung und Grenzen:
//! `docs/internal/jev-2-0-cpu-first-reranking-und-oss-alternativen-2026-12.md`, fuer 4 bis 8 `README.md`.
// Nur der Versuch `physics` braucht `unsafe`, und dort nur `physics::simd` (Kerne mit Laufzeit-Erkennung).
#![cfg_attr(not(feature = "experimental-ben-physics"), forbid(unsafe_code))]
#![deny(unsafe_code)]

mod ben;
pub mod bilinear;
pub mod calibrate;
pub mod cascade;
pub mod cover;
pub mod distill;
pub mod features;
pub mod fusion;
pub mod gbdt;
mod marks;
pub mod multivec;
pub mod online;
#[cfg(feature = "experimental-ben-physics")]
pub mod physics;
pub mod qcache;
mod retrieve;
pub mod standard;
#[cfg(feature = "experimental-storage-native-rerank")]
pub mod stored;
mod text;

pub use ben::{BenScratch, N_BEN};
pub use bilinear::{train_bilinear, train_blend, Bilinear, BilinearParams};
pub use calibrate::{brier, ece, ece_equal_mass, CalSet, Calibrator, Input, Method};
pub use cascade::{calibrate, margin, threshold_for, Cascade, Stage};
pub use cover::{select, CoverParams, Item};
pub use distill::{overlap, soft_gains, DistillParams};
pub use features::{Candidate, Corpus, Scratch, UnitMeta, FEATURES, NOT_QUICK, N_FEATURES};
pub use fusion::{cosine, dense, Dense, Dialog, FusionScratch, DIALOG, FUSION, N_COSINE, N_DENSE, N_DIALOG, N_FUSION};
pub use gbdt::{train, Model, TrainParams, TrainSet};
pub use multivec::{Parts, Quantizer, QueryParts, MAX_PARTS, MULTI, N_MULTI};
pub use online::{Associations, Brains, Feedback, Guard, OnlineError, OnlineParams, Pool, Update};
pub use qcache::{CacheError, CacheStats, QueryCache};
pub use standard::{ben, load_or_ben, Loaded, BEN};
