//! Feste Bestenliste ohne Nachallokation: die Kapazität wird einmal beim Bau
//! reserviert, danach verschiebt `push` nur Elemente innerhalb des Puffers.

/// Ein Treffer: Eintrags-ID und Wert (größer = besser).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub id: u64,
    pub score: f32,
}

/// Die `k` besten Treffer, absteigend nach `score`, bei Gleichstand
/// aufsteigend nach `id` (deterministisch).
#[derive(Clone, Debug)]
pub struct TopK {
    k: usize,
    hits: Vec<Hit>,
}

/// `a` steht vor `b`?
#[inline]
fn better(a: &Hit, b: &Hit) -> bool {
    match a.score.total_cmp(&b.score) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => a.id < b.id,
    }
}

impl TopK {
    /// Reserviert Platz für `k` Treffer (`k >= 1`).
    pub fn new(k: usize) -> TopK {
        let k = k.max(1);
        TopK {
            k,
            hits: Vec::with_capacity(k),
        }
    }

    /// Leert die Liste, behält den Puffer.
    pub fn clear(&mut self) {
        self.hits.clear();
    }

    /// Kapazität.
    pub fn k(&self) -> usize {
        self.k
    }

    /// Die Treffer, bester zuerst.
    pub fn hits(&self) -> &[Hit] {
        &self.hits
    }

    /// Fügt `h` ein, wenn er unter die besten `k` kommt.
    #[inline]
    pub fn push(&mut self, h: Hit) {
        if self.hits.len() == self.k {
            match self.hits.last() {
                Some(worst) if better(&h, worst) => {
                    self.hits.pop();
                }
                _ => return,
            }
        }
        let pos = self.hits.partition_point(|x| better(x, &h));
        self.hits.insert(pos, h);
    }

    /// Schwellwert: der schlechteste Treffer, sobald die Liste voll ist.
    #[inline]
    pub(crate) fn full_worst(&self) -> Option<&Hit> {
        if self.hits.len() == self.k {
            self.hits.last()
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_best_k_sorted_and_deterministic() {
        let mut t = TopK::new(3);
        for (id, s) in [(5, 1.0), (1, 3.0), (2, 2.0), (9, 3.0), (3, 0.5), (4, 2.0)] {
            t.push(Hit { id, score: s });
        }
        let ids: Vec<u64> = t.hits().iter().map(|h| h.id).collect();
        assert_eq!(ids, vec![1, 9, 2]);
        let cap = t.hits.capacity();
        for i in 0..1000 {
            t.push(Hit {
                id: i,
                score: (i % 7) as f32,
            });
        }
        assert_eq!(t.hits.capacity(), cap, "kein Nachallokieren");
    }
}
