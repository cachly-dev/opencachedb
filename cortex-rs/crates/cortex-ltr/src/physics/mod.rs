//! Versuch hinter `experimental-ben-physics`, im Standard aus. Messung und Urteil:
//! `bench/experimental-ben-physics/REPORT.md`.
//!
//! * [`codec`]: Hadamard-Drehung und 1 oder 2 Bit je Dimension, dazu MaxSim ueber Tokenvektoren.
//! * [`simd`]: der innere Kern, eine Frage gegen ein Dokument-Token. Alle Fassungen liefern dieselbe ganze Zahl.
//! * [`memory`]: je Klick eine Erinnerung von 128 Byte und ein begrenzter Kern-Zusatz darueber.
pub mod codec;
pub mod memory;
pub mod simd;

pub use codec::{Asked, Bits, Codec, TokenStore};
pub use memory::{Kernel, Memory, RecordError, RECORD};
pub use simd::Simd;
