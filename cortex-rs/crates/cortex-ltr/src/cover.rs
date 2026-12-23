//! Auswahl unter Byte-Budget: maximiere
//!
//!   F(S) = sum_{i in S} rel_i  +  alpha * sum_t idf_t * [t von S getroffen] / sum_t idf_t
//!        + beta * sum_sitzung sqrt(sum_{i in S, sitzung} rel_i)
//!
//! Alle drei Teile sind monoton und submodular (modular; gewichtete Abdeckung; konkav ueber modular),
//! also auch die Summe. Gewaehlt wird gierig nach Zuwachs / Kosten^gamma. Fuer gamma = 1 garantiert das
//! Bessere aus gierig und bestem Einzelstueck mindestens (1 - 1/e) / 2 des Optimums (Khuller, Moss, Naor
//! 1999); fuer andere gamma ist es eine Heuristik ohne Garantie.

use crate::features::sane;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

#[derive(Debug, Clone, Copy)]
pub struct CoverParams {
    pub alpha: f32,
    pub beta: f32,
    pub gamma: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Item {
    /// Relevanz, >= 0. NaN und Negatives zaehlen als 0.
    pub rel: f32,
    pub cost: u32,
    /// Getroffene Fragewoerter.
    pub mask: u64,
    pub session: u32,
}

struct Entry {
    key: f32,
    idx: usize,
    /// Zahl der Gewaehlten, als `key` berechnet wurde.
    round: usize,
}

impl PartialEq for Entry {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Entry {}
impl PartialOrd for Entry {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Entry {
    fn cmp(&self, o: &Self) -> Ordering {
        // groesster Schluessel zuerst, bei Gleichstand der kleinere Index
        self.key.total_cmp(&o.key).then(o.idx.cmp(&self.idx))
    }
}

struct State<'a> {
    idf: &'a [f32],
    total: f32,
    p: CoverParams,
    seen: u64,
    session: HashMap<u32, f32>,
}

impl Item {
    fn worth(&self) -> f32 {
        sane(self.rel)
    }
}

impl State<'_> {
    fn gain(&self, it: &Item) -> f32 {
        let new = it.mask & !self.seen;
        let w: f32 = self
            .idf
            .iter()
            .enumerate()
            .filter(|(i, _)| new >> i & 1 == 1)
            .map(|(_, w)| w)
            .sum();
        let s = self.session.get(&it.session).copied().unwrap_or(0.0);
        let rel = it.worth();
        rel + self.p.alpha * w / self.total + self.p.beta * ((s + rel).sqrt() - s.sqrt())
    }

    fn take(&mut self, it: &Item) {
        self.seen |= it.mask;
        *self.session.entry(it.session).or_default() += it.worth();
    }
}

/// Indizes der gewaehlten Stuecke in Auswahlfolge; die Kosten bleiben <= `budget`.
/// `idf[b]` ist das Gewicht des Bits b in [`Item::mask`]; Gewichte ohne Bit (ab 64) zaehlen nicht, kaputte als 0.
pub fn select(items: &[Item], idf: &[f32], budget: u32, p: CoverParams) -> Vec<usize> {
    let idf: Vec<f32> = idf.iter().take(64).map(|w| sane(*w)).collect();
    let total = idf.iter().sum::<f32>().max(1e-9);
    let mut st = State {
        idf: &idf,
        total,
        p,
        seen: 0,
        session: HashMap::new(),
    };
    let key = |g: f32, it: &Item| g / (it.cost.max(1) as f32).powf(p.gamma);
    let fits = |(_, it): &(usize, &Item)| it.cost <= budget;
    let mut heap: BinaryHeap<Entry> = (items.iter().enumerate().filter(fits))
        .map(|(idx, it)| Entry {
            key: key(st.gain(it), it),
            idx,
            round: 0,
        })
        .collect();
    let single = (items.iter().enumerate().filter(fits))
        .map(|(i, it)| (i, st.gain(it)))
        .reduce(|a, b| if b.1 > a.1 { b } else { a });
    let (mut out, mut used, mut value) = (Vec::new(), 0u32, 0.0f32);
    while let Some(e) = heap.pop() {
        let it = &items[e.idx];
        if it.cost > budget - used {
            continue; // passt nie mehr, der Rest wird nur kleiner
        }
        let g = st.gain(it);
        if e.round < out.len() {
            // Lazy Greedy (Minoux 1978): Zuwaechse fallen nur, also erst neu rechnen, wenn oben
            heap.push(Entry {
                key: key(g, it),
                idx: e.idx,
                round: out.len(),
            });
            continue;
        }
        if g.is_nan() || g <= 0.0 {
            break;
        }
        st.take(it);
        used += it.cost;
        value += g;
        out.push(e.idx);
    }
    match single {
        Some((i, v)) if v > value => vec![i],
        _ => out,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(items: &[Item], idf: &[f32], s: &[usize], p: CoverParams) -> f32 {
        let total = idf.iter().sum::<f32>().max(1e-9);
        let mut st = State {
            idf,
            total,
            p,
            seen: 0,
            session: HashMap::new(),
        };
        let mut v = 0.0;
        for &i in s {
            v += st.gain(&items[i]);
            st.take(&items[i]);
        }
        v
    }

    #[test]
    fn budget_guarantee_and_laziness_against_brute_force() {
        let mut z = 1u64;
        let mut rnd = |m: u64| {
            z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (z >> 33) % m
        };
        let idf = [1.0, 2.0, 0.5, 3.0, 1.5];
        for round in 0..300 {
            let items: Vec<Item> = (0..10)
                .map(|_| Item {
                    rel: rnd(100) as f32 / 100.0,
                    cost: 1 + rnd(30) as u32,
                    mask: rnd(32),
                    session: rnd(3) as u32,
                })
                .collect();
            let gamma = [0.0, 0.5, 1.0][round % 3];
            let p = CoverParams {
                alpha: 1.0,
                beta: 0.7,
                gamma,
            };
            let budget = 10 + rnd(60) as u32;
            let got = select(&items, &idf, budget, p);
            assert!(got.iter().map(|&i| items[i].cost).sum::<u32>() <= budget);
            assert_eq!(got, eager(&items, &idf, budget, p), "lazy == eager");
            if gamma == 1.0 {
                let best = (0u32..1 << 10)
                    .map(|m| (0..10).filter(|i| m >> i & 1 == 1).collect::<Vec<usize>>())
                    .filter(|s| s.iter().map(|&i| items[i].cost).sum::<u32>() <= budget)
                    .map(|s| value(&items, &idf, &s, p))
                    .fold(0.0, f32::max);
                let v = value(&items, &idf, &got, p);
                assert!(v >= 0.316 * best - 1e-4, "{v} gegen {best}");
            }
        }
    }

    /// Gierig ohne Heap: alle Zuwaechse in jeder Runde neu.
    fn eager(items: &[Item], idf: &[f32], budget: u32, p: CoverParams) -> Vec<usize> {
        let total = idf.iter().sum::<f32>().max(1e-9);
        let mut st = State {
            idf,
            total,
            p,
            seen: 0,
            session: HashMap::new(),
        };
        let single = (0..items.len())
            .filter(|&i| items[i].cost <= budget)
            .map(|i| (i, st.gain(&items[i])))
            .reduce(|a, b| if b.1 > a.1 { b } else { a });
        let (mut out, mut used, mut v) = (vec![], 0, 0.0);
        loop {
            let next = (0..items.len())
                .filter(|i| !out.contains(i) && items[*i].cost <= budget - used)
                .map(|i| (i, st.gain(&items[i]) / (items[i].cost as f32).powf(p.gamma)))
                .reduce(|a, b| if b.1 > a.1 { b } else { a });
            let Some((i, k)) = next.filter(|n| n.1 > 0.0) else {
                break;
            };
            let _ = k;
            v += st.gain(&items[i]);
            st.take(&items[i]);
            used += items[i].cost;
            out.push(i);
        }
        match single {
            Some((i, s)) if s > v => vec![i],
            _ => out,
        }
    }

    #[test]
    fn coverage_beats_repetition() {
        let it = |rel, mask, session| Item {
            rel,
            cost: 10,
            mask,
            session,
        };
        let items = [it(1.0, 0b01, 0), it(0.9, 0b01, 0), it(0.5, 0b10, 1)];
        let p = |alpha| CoverParams {
            alpha,
            beta: 0.0,
            gamma: 0.0,
        };
        assert_eq!(select(&items, &[1.0, 1.0], 20, p(0.0)), [0, 1]);
        assert_eq!(select(&items, &[1.0, 1.0], 20, p(2.0)), [0, 2]);
        assert!(select(&items, &[1.0, 1.0], 9, p(2.0)).is_empty());
        assert!(select(&[], &[], 9, p(2.0)).is_empty());
    }
}
