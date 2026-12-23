//! Schlüsselwahl wie in YCSB: `ScrambledZipfianGenerator` mit seinen festen Werten. Wenige Schlüssel bekommen die meisten
//! Zugriffe, und FNV verteilt sie über den ganzen Schlüsselraum.

use crate::Rng;

const THETA: f64 = 0.99;
/// YCSB zieht immer aus so vielen Rängen und rechnet dann modulo; `ZETA` ist die Summe dazu.
const RANKS: f64 = 1e10;
const ZETA: f64 = 26.469_028_201_783_02;

#[derive(Clone, Copy)]
pub struct Zipf {
    alpha: f64,
    eta: f64,
    second: f64,
}

impl Zipf {
    pub fn new() -> Self {
        let second = 1.0 + 0.5f64.powf(THETA);
        Zipf {
            alpha: 1.0 / (1.0 - THETA),
            eta: (1.0 - (2.0 / RANKS).powf(1.0 - THETA)) / (1.0 - second / ZETA),
            second,
        }
    }
    fn rank(&self, u: f64) -> u64 {
        let uz = u * ZETA;
        if uz < 1.0 {
            return 0;
        }
        if uz < self.second {
            return 1;
        }
        (RANKS * (self.eta * u - self.eta + 1.0).powf(self.alpha)) as u64
    }
    /// Nummer eines Datensatzes unter `n`.
    pub fn next(&self, rng: &mut Rng, n: u64) -> u64 {
        fnv(self.rank(rng.below(1 << 53) as f64 / (1u64 << 53) as f64)) % n
    }
}

fn fnv(v: u64) -> u64 {
    let h = v.to_le_bytes().iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(1_099_511_628_211)
    });
    (h as i64).unsigned_abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rang 0 bekommt 1/zeta = 3,78 % der Zugriffe, Rang 1 davon den Anteil 0,5^0,99.
    #[test]
    fn the_hottest_keys_get_their_share() {
        let (z, mut rng, n) = (Zipf::new(), Rng(1), 1_000_000);
        let mut hits = std::collections::HashMap::new();
        for _ in 0..n {
            *hits.entry(z.next(&mut rng, 1_000_000)).or_insert(0u32) += 1;
        }
        let share = |rank| f64::from(hits[&(fnv(rank) % 1_000_000)]) / f64::from(n);
        assert!((share(0) - 0.03778).abs() < 0.001, "{}", share(0));
        assert!((share(1) - 0.01902).abs() < 0.001, "{}", share(1));
    }
}
