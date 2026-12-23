//! Modul 4b: Belegauswahl als Mengenproblem.
//!
//! Punktweise Reranker bewerten jeden Text für sich und füllen die Spitze mit Kopien desselben
//! Belegs. Hier zählt, wie viel eine *Menge* von der Frage deckt. Jede Facette `j` (Fragetoken,
//! Teilfrage) hat Gewicht `w_j`, `p_ij ∈ [0,1]` sagt, wie gut Kandidat `i` sie belegt:
//!
//! ```text
//! F(S) = Σ_{i∈S} a_i + Σ_j w_j · (1 − Π_{Herkunft g} (1 − max_{i∈S∩g} p_ij))
//! ```
//!
//! *Innerhalb* einer Herkunft zählt nur der stärkste Beleg (Kopien bringen exakt 0), *zwischen*
//! Herkünften ein Noisy-Or. **F ist monoton und submodular:** Der Zugewinn von `i` aus `g` ist
//! `(p − f_g)₊ · Π_{h≠g}(1 − f_h)`; beide Faktoren fallen, wenn `S` wächst, und die Summe mit
//! `a_i ≥ 0` ist modular. Gieriges Wählen erreicht deshalb mindestens `1 − 1/e` des Optimums.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::{ensure, Invalid};

/// Kandidaten einer Frage. `support` zeilenweise: Kandidat × Facette.
#[derive(Debug, Clone, Copy)]
pub struct Evidence<'a> {
    pub support: &'a [f32],
    pub weights: &'a [f32],
    /// Herkunft je Kandidat (Quelle, Autor, Dublettengruppe).
    pub origins: &'a [u32],
    /// Einzelpunktwert je Kandidat, `>= 0`.
    pub prior: &'a [f32],
}

#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    pub picks: Vec<usize>,
    /// Zugewinn je Wahl, fallend.
    pub gains: Vec<f32>,
    pub value: f32,
    /// Obere Schranke des Optimums *dieser* Eingabe; `value / bound` ist oft weit besser als 0,63.
    pub bound: f32,
}

struct Entry {
    gain: f32,
    index: usize,
    round: usize,
}

impl Ord for Entry {
    fn cmp(&self, o: &Self) -> Ordering {
        self.gain.total_cmp(&o.gain).then(o.index.cmp(&self.index))
    }
}
impl PartialOrd for Entry {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl PartialEq for Entry {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o).is_eq()
    }
}
impl Eq for Entry {}

/// Deckung der bisherigen Auswahl.
struct Cover {
    groups: Vec<usize>,
    facets: usize,
    /// Stärkster Beleg je Herkunft und Facette.
    best: Vec<f32>,
}

impl Cover {
    fn new(e: &Evidence) -> Self {
        let mut ids: Vec<u32> = e.origins.to_vec();
        ids.sort_unstable();
        ids.dedup();
        let groups = e.origins.iter().map(|o| ids.partition_point(|x| x < o)).collect();
        Self {
            groups,
            facets: e.weights.len(),
            best: vec![0.0; ids.len() * e.weights.len()],
        }
    }

    /// `Π_{h≠g}(1 − f_h)`, frisch multipliziert: Teilen durch `1 − f_g` scheitert bei `f_g = 1`.
    fn others(&self, g: usize, j: usize) -> f32 {
        self.best
            .iter()
            .skip(j)
            .step_by(self.facets)
            .enumerate()
            .filter(|(h, _)| *h != g)
            .map(|(_, f)| 1.0 - f)
            .product()
    }

    fn gain(&self, e: &Evidence, i: usize) -> f32 {
        let (m, g) = (self.facets, self.groups[i]);
        let row = &e.support[i * m..(i + 1) * m];
        let cover: f32 = (0..m)
            .map(|j| {
                let up = row[j] - self.best[g * m + j];
                if up > 0.0 {
                    e.weights[j] * up * self.others(g, j)
                } else {
                    0.0
                }
            })
            .sum();
        e.prior[i] + cover
    }

    fn add(&mut self, e: &Evidence, i: usize) {
        let (m, g) = (self.facets, self.groups[i]);
        for j in 0..m {
            let b = &mut self.best[g * m + j];
            *b = b.max(e.support[i * m + j]);
        }
    }
}

impl Evidence<'_> {
    fn check(&self) -> Result<(), Invalid> {
        let n = self.origins.len();
        let nonneg = |v: &[f32]| v.iter().all(|x| x.is_finite() && *x >= 0.0);
        ensure(!self.weights.is_empty(), "keine Facetten")?;
        ensure(
            self.prior.len() == n && self.support.len() == n * self.weights.len(),
            "Laengen passen nicht",
        )?;
        ensure(nonneg(self.weights) && nonneg(self.prior), "Gewichte muessen >= 0 sein")?;
        ensure(
            self.support.iter().all(|p| (0.0..=1.0).contains(p)),
            "support ausserhalb [0, 1]",
        )
    }

    /// `F(S)` für eine beliebige Menge (ohne doppelte Indizes).
    pub fn value(&self, set: &[usize]) -> Result<f32, Invalid> {
        self.check()?;
        ensure(set.iter().all(|i| *i < self.origins.len()), "Index unbekannt")?;
        let mut c = Cover::new(self);
        Ok(set
            .iter()
            .map(|&i| {
                let g = c.gain(self, i);
                c.add(self, i);
                g
            })
            .sum())
    }

    /// Wählt bis zu `k` Kandidaten, faul gierig: Alte Zugewinne sind wegen der Submodularität
    /// obere Schranken, also wird nur nachgerechnet, was oben im Haufen liegt.
    pub fn select(&self, k: usize) -> Result<Selection, Invalid> {
        self.check()?;
        let mut c = Cover::new(self);
        let mut heap: BinaryHeap<Entry> = (0..self.origins.len())
            .map(|index| Entry {
                gain: c.gain(self, index),
                index,
                round: 0,
            })
            .collect();
        let k = k.min(heap.len());
        let (mut picks, mut gains) = (Vec::with_capacity(k), Vec::with_capacity(k));
        while picks.len() < k {
            let Some(mut top) = heap.pop() else { break };
            if top.round < picks.len() {
                top.gain = c.gain(self, top.index);
                top.round = picks.len();
                heap.push(top);
                continue;
            }
            c.add(self, top.index);
            picks.push(top.index);
            gains.push(top.gain);
        }
        let value = gains.iter().sum();
        // OPT ≤ F(S) + Summe der k größten Zugewinne auf S (Submodularität).
        let mut rest: Vec<f32> = heap.iter().map(|e| c.gain(self, e.index)).collect();
        rest.sort_unstable_by(|a, b| b.total_cmp(a));
        let bound = value + rest.iter().take(k).sum::<f32>();
        Ok(Selection {
            picks,
            gains,
            value,
            bound,
        })
    }
}
