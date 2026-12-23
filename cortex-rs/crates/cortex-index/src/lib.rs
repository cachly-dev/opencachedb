//! cortex-index: reiner Rechenkern fuer die Abfrage der cortex-rs-Speicherschicht.
//!
//! Vier Bausteine, jeder ohne Heap-Allokation im Suchpfad, sobald der
//! zugehoerige Sucher einmal angelegt ist:
//!
//! * [`bm25`]: BM25+ ueber blockweise kodierte Posting-Listen (128 Dokumente je
//!   Block, Delta + Bitpacking oder Bitmap fuer dichte Bloecke) mit Block-Max
//!   WAND und einem fensterweisen Block-Max-/MaxScore-Pfad fuer dichte
//!   Anfragen. Die Top-k sind bitgleich zum erschoepfenden Referenzlauf
//!   ([`bm25::Bm25Index::exhaustive`]).
//! * [`vector`]: Zwei-Stufen-Vektorsuche. Stufe 1 = 1-Bit-Codes, XOR + POPCNT
//!   ueber einen flachen `u64`-Slab; Stufe 2 = asymmetrisches int8-Rescore
//!   (Anfrage als `i16`-Gewichtszeile, Datenbank als `i8`).
//! * [`graph`]: Compressed-Sparse-Row-Graph fuer `ersetzt`, `widerspricht`
//!   und `verwandt`, 8 Byte je Kante, 2-Hop-Traversal und Konflikt-Invalidierung.
//! * [`filter`]: Xor8-Filter (statisch) und geblockter Bloom-Filter
//!   (einfuegbar) fuer O(1)-Duplikat- und Negativ-Abfragen.
//!
//! [`simd`] waehlt die Kerne zur Laufzeit (`is_x86_feature_detected!`) und hat
//! fuer jede CPU einen portablen Pfad. [`synth`] erzeugt die reproduzierbaren
//! Testdaten (fester Seed).
//!
//! Die Datenquelle ist absichtlich schlank: Dokumente kommen als Term-Ids
//! (`&[u32]`), Vektoren als `&[f32]` bzw. fertig kodiert als Slices
//! ([`vector::VectorView`]), Kanten als Tripel. So kann cortex-store die
//! Bausteine spaeter ueber eigene Puffer oder ein mmap anbinden.

#![deny(unsafe_op_in_unsafe_fn)]

mod bitpack;
pub mod bm25;
pub mod detmath;
pub mod filter;
pub mod graph;
pub mod simd;
pub mod synth;
mod topk;
pub mod vector;

pub use bm25::{Bm25Builder, Bm25Index, Bm25Params, Bm25Searcher, Hit, Strategy};
pub use filter::{hash64, BlockedBloom, Xor8};
pub use graph::{CsrGraph, Edge, EdgeKind, GraphBuilder, KindMask, Mark, Reached, Traversal};
pub use simd::Simd;
pub use vector::{TwoStageSearcher, VecHit, VectorSet, VectorView};
