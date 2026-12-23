//! # cortex-store — persistente Zero-Copy-Speicherschicht der Cortex-Engine
//!
//! Ein Mandant (Brain) = ein Verzeichnis mit zwei Dateien:
//!
//! * `vectors.slab` — per mmap eingeblendet. Kopf (Magic, Version, Prüfsumme)
//!   und Chunks mit Structure-of-Arrays: 1-Bit-Binärvektoren, int8-Vektoren,
//!   f32-Skalen, `valid_from`, `valid_until`; jede Spalte beginnt auf einer
//!   64-Byte-Cacheline. Ein ruhender Mandant belegt keinen eigenen Heap für
//!   Vektoren: die Seiten gehören dem Seitencache des Betriebssystems, der sie
//!   bei Bedarf verdrängt. Layout: `README.md` des Crates.
//! * `meta.redb` — bi-temporale Metadaten (`valid_from`, `valid_until`,
//!   `recorded_at`, `superseded_by`) und inhaltsadressierte Zstd-Nutzlasten
//!   (gleicher Inhalt = ein Blob) in redb (ACID, MVCC, absturzsicher).
//!
//! Das Zusammenspiel beider Dateien und warum ein Absturz an jeder Stelle
//! einen konsistenten Zustand hinterlässt, steht in [`store`].
//!
//! Dazu kommen zwei **abgeleitete** Dateien, die jederzeit neu gebaut werden können:
//!
//! * `vectors.rbq` je Mandant — 1-Bit-RaBitQ-Codes mit 8 Byte Metadaten je Vektor
//!   ([`rabitq`], [`Store::search_rabitq`]).
//! * `.brains.cxd` im Wurzelverzeichnis — ein 512-Byte-Deskriptor je ruhendem Brain
//!   ([`descriptor`]). [`budget`] verfolgt, wie viel Seitencache wache Brains belegen dürfen.
//!
//! `unsafe` steht nur in `slab.rs` (Einblenden per mmap) und `kernels.rs` (AVX2).

#![deny(unsafe_code)]
#![warn(missing_debug_implementations)]

pub mod budget;
mod crc32;
pub mod descriptor;
pub mod error;
mod kernels;
pub mod meta;
pub mod quant;
pub mod rabitq;
mod rabitq_index;
pub mod slab;
pub mod snapshot;
pub mod store;
pub mod topk;

pub use budget::{CgroupMemory, PageCacheBudget};
pub use descriptor::{BrainDescriptor, BrainTable, RecoveryReport};
pub use error::{Result, StoreError};
pub use kernels::kernel_name;
pub use quant::Query;
pub use rabitq::RabitqQuery;
pub use rabitq_index::BuildReport;
pub use slab::{Geometry, OPEN};
pub use snapshot::StoreSnapshot;
pub use store::{
    blob_is_compressed, tenant_dir, ChunkView, Chunks, CrashPoint, Entry, Filter, OpenTimings, Options, RabitqParams,
    RabitqScratch, RabitqStats, ScrubReport, Stats, Store, VerifyReport, WriteBatch,
};
pub use topk::{Hit, TopK};
