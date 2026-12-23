//! One bit per dimension in the manner of RaBitQ, over hashed words and character trigrams instead of the vector of a
//! neural encoder. It sees shared word parts ("firmware" and "Firmwareupdate"), not synonyms.
//!
//! The counts go through random signs and a Walsh-Hadamard transform, a cheap stand-in for RaBitQ's random rotation.
//! The document keeps the signs and `|o| / Σ|o_i|`; the query stays unquantised. The estimate of the cosine is then
//! `Σ q_i·sign(o_i) · |o| / (Σ|o_i| · |q|)`. Everything up to the last line is integer arithmetic: the ESP32-C6 has no FPU.

use crate::text::{for_each_trigram, for_each_word};

const DIM: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Sketch {
    bits: [u32; DIM / 32],
    /// `|o| / Σ|o_i|`, 0 for a text without words.
    scale: f32,
}

/// A query, rotated but not quantised.
pub(crate) struct Probe {
    q: [i32; DIM],
    /// `1 / |q|`, 0 for a query without words.
    inv: f32,
}

fn rotated(text: &str) -> [i32; DIM] {
    let mut v = [0i32; DIM];
    let mut add = |h: u32, weight: i32| {
        let h = h.wrapping_mul(0x9e37_79b9);
        v[(h >> 24) as usize] += if h >> 23 & 1 == 0 { weight } else { -weight };
    };
    for_each_word(text, |w| add(w.hash, 2));
    for_each_trigram(text, |h| add(h, 1));
    let mut half = 1;
    while half < DIM {
        for block in v.chunks_exact_mut(2 * half) {
            let (a, b) = block.split_at_mut(half);
            for (x, y) in a.iter_mut().zip(b) {
                // Texts have at most a few hundred features; wrapping only keeps absurd input from panicking.
                (*x, *y) = (x.wrapping_add(*y), x.wrapping_sub(*y));
            }
        }
        half *= 2;
    }
    v
}

fn norm(v: &[i32]) -> f32 {
    libm::sqrtf(v.iter().map(|x| i64::from(*x).pow(2)).fold(0i64, i64::saturating_add) as f32)
}

impl Sketch {
    pub const BYTES: usize = DIM / 8 + 4;

    pub fn new(text: &str) -> Self {
        let v = rotated(text);
        let mut bits = [0u32; DIM / 32];
        for (i, _) in v.iter().enumerate().filter(|(_, x)| **x >= 0) {
            bits[i / 32] |= 1 << (i % 32);
        }
        let sum: i64 = v.iter().map(|x| i64::from(*x).abs()).sum();
        let scale = if sum > 0 { norm(&v) / sum as f32 } else { 0.0 };
        Self { bits, scale }
    }

    pub fn to_bytes(&self) -> [u8; Self::BYTES] {
        let mut out = [0; Self::BYTES];
        let words = self.bits.iter().copied().chain([self.scale.to_bits()]);
        for (o, w) in out.chunks_exact_mut(4).zip(words) {
            o.copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// `None` if the bytes cannot be a sketch.
    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        if b.len() != Self::BYTES {
            return None;
        }
        let mut words = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        let mut bits = [0; DIM / 32];
        for (o, w) in bits.iter_mut().zip(&mut words) {
            *o = w;
        }
        let scale = f32::from_bits(words.next()?);
        // |o| / Σ|o_i| lies between 1/sqrt(DIM) and 1.
        (0.0..=1.0).contains(&scale).then_some(Self { bits, scale })
    }
}

impl Probe {
    pub fn new(text: &str) -> Self {
        let q = rotated(text);
        let n = norm(&q);
        Self {
            q,
            inv: if n > 0.0 { 1.0 / n } else { 0.0 },
        }
    }

    /// Estimated cosine, -1 to 1.
    pub fn cosine(&self, s: &Sketch) -> f32 {
        let mut sum = 0i64;
        for (part, bits) in self.q.chunks_exact(32).zip(s.bits) {
            for (i, x) in part.iter().enumerate() {
                sum += i64::from(if bits >> i & 1 == 1 { *x } else { x.wrapping_neg() });
            }
        }
        (sum as f32 * s.scale * self.inv).clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exact(a: &str, b: &str) -> f32 {
        let (a, b) = (rotated(a), rotated(b));
        let dot: i64 = a.iter().zip(&b).map(|(x, y)| i64::from(*x) * i64::from(*y)).sum();
        dot as f32 / (norm(&a) * norm(&b))
    }

    #[test]
    fn estimates_the_cosine() {
        let texts = [
            "battery drains overnight when the display stays on",
            "the battery drains overnight",
            "firmware update over bluetooth",
            "Firmwareupdate via Bluetooth",
            "weather in Berlin is fine",
        ];
        for a in texts {
            for b in texts {
                let (e, x) = (Probe::new(a).cosine(&Sketch::new(b)), exact(a, b));
                assert!((e - x).abs() < 0.2, "{a} / {b}: {e} vs {x}");
            }
            assert!(Probe::new(a).cosine(&Sketch::new(a)) > 0.95);
        }
        // Shared word parts count, although no word is the same.
        let q = Probe::new("firmware updates");
        assert!(q.cosine(&Sketch::new("Firmwareupdate")) > q.cosine(&Sketch::new("weather in Berlin")) + 0.3);
    }

    #[test]
    fn bytes_round_trip_and_nonsense_is_refused() {
        let s = Sketch::new("grey cat");
        assert_eq!(Sketch::from_bytes(&s.to_bytes()), Some(s));
        let mut b = s.to_bytes();
        b[32..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(Sketch::from_bytes(&b), None);
        assert_eq!(Sketch::from_bytes(&b[1..]), None);
        assert_eq!(Probe::new("").cosine(&s), 0.0);
        assert_eq!(Probe::new("cat").cosine(&Sketch::new("")), 0.0);
    }
}
