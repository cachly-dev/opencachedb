//! Ein Gedaechtnis aus Klicks: jede Rueckmeldung bleibt eine eigene Erinnerung, statt in gemeinsame Gewichte zu fliessen.
//!
//! ```text
//! κ_i = max(0, (cos(q, q_i) − c0) / (1 − c0))^p
//! r(q, d) = α · Σ_i κ_i · y_i(d) / (λ + Σ_i κ_i)       y = 1 fuer den Klick, −β fuer uebersprungene Treffer
//! ```
//!
//! **Warum das nicht vergisst:** `|r| <= α`, und hat eine Frage keinen Nachbarn ueber `c0`, ist `r` genau 0. Fremde Fragen
//! behalten dann bitgleich die Reihenfolge des Grundmodells. Ein gemeinsamer Gewichtsvektor kann das nicht zusagen.
//!
//! Je Erinnerung [`RECORD`] = 128 Byte, zwei Cache-Zeilen: 96 Byte Frage in 2 Bit, 4 Byte Faktor, Klick und bis zu fuenf
//! uebersprungene Treffer zu je 4 Byte, 4 Byte Pruefsumme.

use super::codec::{Bits, Codec};
use super::simd::{Simd, DIM, PACKED};

/// Bytes je gespeicherter Erinnerung.
pub const RECORD: usize = 128;
const SKIPPED: usize = 5;
const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kernel {
    /// Kosinus, ab dem eine fruehere Frage zaehlt.
    pub floor: f32,
    /// Exponent `p`.
    pub power: i32,
    /// Hoechster Zusatz in Logits, `α`.
    pub reach: f32,
    /// `λ`: so viel Gewicht zaehlt fuer "keine Aenderung".
    pub shrink: f32,
    /// `β`: Abzug fuer Treffer, die ueber dem Klick standen.
    pub skip: f32,
    /// Hoechstzahl Erinnerungen; die aelteste weicht.
    pub capacity: usize,
}

impl Default for Kernel {
    /// Gewaehlt auf Strom-Fragen: der hoechste Gewinn unter den Einstellungen, die fremde Fragen nirgends um mehr als 0,3
    /// Punkte verschlechtern (`bench/experimental-ben-physics/ergebnisse/wahl.md`).
    fn default() -> Self {
        Self {
            floor: 0.85,
            power: 1,
            reach: 4.0,
            shrink: 0.2,
            skip: 0.25,
            capacity: 4096,
        }
    }
}

#[derive(Clone)]
struct Trace {
    code: [u8; PACKED],
    scale: f32,
    hit: u32,
    skipped: [u32; SKIPPED],
}

#[derive(Debug, PartialEq, Eq)]
pub enum RecordError {
    /// Falsche Laenge.
    Length,
    /// Pruefsumme oder Zahl kaputt.
    Broken,
}

/// Gedaechtnis EINES Mandanten.
pub struct Memory {
    p: Kernel,
    codec: Codec,
    traces: Vec<Trace>,
    /// Platz, der als naechster ueberschrieben wird, sobald der Speicher voll ist.
    next: usize,
}

fn fnv(b: &[u8]) -> u32 {
    b.iter()
        .fold(0x811c_9dc5, |h, x| (h ^ u32::from(*x)).wrapping_mul(0x0100_0193))
}

fn unit(v: &[f32]) -> Option<Vec<f32>> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    (v.len() == DIM && n.is_finite() && n > 1e-9).then(|| v.iter().map(|x| x / n).collect())
}

impl Trace {
    fn to_bytes(&self) -> [u8; RECORD] {
        let mut b = [0u8; RECORD];
        b[..PACKED].copy_from_slice(&self.code);
        b[96..100].copy_from_slice(&self.scale.to_le_bytes());
        b[100..104].copy_from_slice(&self.hit.to_le_bytes());
        for (o, s) in b[104..124].chunks_exact_mut(4).zip(self.skipped) {
            o.copy_from_slice(&s.to_le_bytes());
        }
        let sum = fnv(&b[..124]);
        b[124..].copy_from_slice(&sum.to_le_bytes());
        b
    }

    fn from_bytes(b: &[u8]) -> Result<Self, RecordError> {
        let b: &[u8; RECORD] = b.try_into().map_err(|_| RecordError::Length)?;
        let word = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        let scale = f32::from_bits(word(96));
        // Der Faktor eines Einheitsvektors liegt weit unter 1; ein groesserer waere ein falscher Kosinus.
        if word(124) != fnv(&b[..124]) || !(0.0..1.0).contains(&scale) || word(100) == NONE {
            return Err(RecordError::Broken);
        }
        Ok(Self {
            code: b[..PACKED].try_into().expect("96 Byte"),
            scale,
            hit: word(100),
            skipped: std::array::from_fn(|k| word(104 + 4 * k)),
        })
    }
}

impl Memory {
    /// `None` bei unbrauchbaren Einstellungen.
    pub fn new(p: Kernel) -> Option<Self> {
        let ok = (-1.0..1.0).contains(&p.floor)
            && (1..=16).contains(&p.power)
            && (0.0..=1e3).contains(&p.reach)
            && (1e-6..=1e6).contains(&p.shrink)
            && (0.0..=1.0).contains(&p.skip)
            && p.capacity > 0;
        ok.then(|| Self {
            p,
            codec: Codec::new(Bits::Two, true, &[]).expect("ohne Mitte immer gueltig"),
            traces: Vec::new(),
            next: 0,
        })
    }

    pub fn len(&self) -> usize {
        self.traces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.traces.is_empty()
    }

    fn keep(&mut self, t: Trace) {
        if self.traces.len() < self.p.capacity {
            self.traces.push(t);
        } else {
            self.traces[self.next] = t;
            self.next = (self.next + 1) % self.p.capacity;
        }
    }

    /// Merkt sich einen Klick. `shown` ist die gezeigte Reihenfolge; Treffer ueber dem Klick gelten als uebersprungen
    /// (die ersten fuenf). Die Rueckgabe gehoert in den dauerhaften Speicher, [`Memory::restore`] liest sie wieder.
    /// `None`, wenn der Fragevektor nicht taugt oder die Nummer des Klicks reserviert ist.
    pub fn remember(&mut self, q: &[f32], hit: u32, shown: &[u32]) -> Option<[u8; RECORD]> {
        let (code, scale) = self.codec.encode(&unit(q)?)?;
        if hit == NONE {
            return None;
        }
        let mut skipped = [NONE; SKIPPED];
        let above = shown.iter().take_while(|&&u| u != hit);
        skipped.iter_mut().zip(above).for_each(|(s, &u)| *s = u);
        let t = Trace {
            code,
            scale,
            hit,
            skipped,
        };
        let b = t.to_bytes();
        self.keep(t);
        Some(b)
    }

    /// Nimmt eine gespeicherte Erinnerung wieder auf.
    pub fn restore(&mut self, record: &[u8]) -> Result<(), RecordError> {
        self.keep(Trace::from_bytes(record)?);
        Ok(())
    }

    /// Loescht jede Erinnerung an `unit`. Fuer geloeschte Texte.
    pub fn forget(&mut self, unit: u32) {
        self.traces.rotate_left(self.next); // aelteste zuerst, sonst stimmt die Verdraengung danach nicht
        self.next = 0;
        self.traces.retain(|t| t.hit != unit);
        for s in self.traces.iter_mut().flat_map(|t| &mut t.skipped) {
            if *s == unit {
                *s = NONE;
            }
        }
    }

    /// Addiert den Zusatz auf `scores` (gleiche Reihenfolge wie `units`). `false`: kein Nachbar, nichts geaendert.
    pub fn add(&self, simd: Simd, q: &[f32], units: &[u32], scores: &mut [f32]) -> bool {
        assert_eq!(units.len(), scores.len(), "je Kandidat ein Punkt");
        let Some(asked) = unit(q).and_then(|q| self.codec.single(&q)) else {
            return false;
        };
        let mut near = Vec::new();
        for t in &self.traces {
            let cos = asked.cos(simd, &t.code, t.scale);
            if cos > self.p.floor {
                // Der Schaetzer kann knapp ueber 1 liegen.
                let k = ((cos - self.p.floor) / (1.0 - self.p.floor)).min(1.0);
                near.push((k.powi(self.p.power), t));
            }
        }
        if near.is_empty() {
            return false;
        }
        let all: f32 = near.iter().map(|n| n.0).sum();
        for (&u, s) in units.iter().zip(scores) {
            let mut y = 0.0;
            for (k, t) in &near {
                if t.hit == u {
                    y += k;
                } else if t.skipped.contains(&u) {
                    y -= self.p.skip * k;
                }
            }
            *s += self.p.reach * y / (self.p.shrink + all);
        }
        true
    }
}
