//! Begrenzte Top-k-Auswahl ohne Allokation nach `reset`.

/// Ein Treffer. Ordnung: `score` absteigend, bei Gleichstand `doc` aufsteigend.
/// In der Vektorsuche ist `doc` die Zeilennummer des Vektors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub doc: u32,
    pub score: f32,
}

#[inline]
pub(crate) fn better(a: &Hit, b: &Hit) -> bool {
    a.score > b.score || (a.score == b.score && a.doc < b.doc)
}

pub(crate) fn sort_hits(h: &mut [Hit]) {
    h.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then(a.doc.cmp(&b.doc)));
}

/// Min-Heap nach [`better`]: an der Wurzel steht der schlechteste Treffer.
#[derive(Default)]
pub(crate) struct TopK {
    k: usize,
    heap: Vec<Hit>,
}

impl TopK {
    /// Leert den Heap; reserviert nur, wenn `k` groesser ist als je zuvor.
    pub fn reset(&mut self, k: usize) {
        self.k = k;
        self.heap.clear();
        self.heap.reserve(k);
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.heap.len() == self.k
    }

    /// Score des schlechtesten behaltenen Treffers (nur sinnvoll, wenn voll).
    #[inline]
    pub fn threshold(&self) -> f32 {
        self.heap[0].score
    }

    /// Nimmt `x` auf, wenn es unter die besten `k` kommt. `true` = aufgenommen.
    #[inline]
    pub fn push(&mut self, x: Hit) -> bool {
        if self.k == 0 {
            return false;
        }
        if self.heap.len() < self.k {
            self.heap.push(x);
            let mut i = self.heap.len() - 1;
            while i > 0 {
                let p = (i - 1) / 2;
                if better(&self.heap[p], &self.heap[i]) {
                    self.heap.swap(p, i);
                    i = p;
                } else {
                    break;
                }
            }
            return true;
        }
        if !better(&x, &self.heap[0]) {
            return false;
        }
        self.heap[0] = x;
        let h = &mut self.heap;
        let mut i = 0;
        loop {
            let l = 2 * i + 1;
            let r = l + 1;
            let mut w = i;
            if l < h.len() && better(&h[w], &h[l]) {
                w = l;
            }
            if r < h.len() && better(&h[w], &h[r]) {
                w = r;
            }
            if w == i {
                return true;
            }
            h.swap(i, w);
            i = w;
        }
    }

    /// Schreibt die Treffer sortiert nach `out` (vorher geleert).
    pub fn sorted_into(&self, out: &mut Vec<Hit>) {
        out.clear();
        out.extend_from_slice(&self.heap);
        sort_hits(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::Rng;

    #[test]
    fn equals_full_sort() {
        let mut rng = Rng::new(5);
        for k in [0usize, 1, 3, 10, 100] {
            let xs: Vec<Hit> = (0..300)
                .map(|i| Hit {
                    doc: i,
                    score: rng.below(40) as f32,
                })
                .collect();
            let mut t = TopK::default();
            t.reset(k);
            for &x in &xs {
                t.push(x);
            }
            let mut got = Vec::new();
            t.sorted_into(&mut got);
            let mut want = xs.clone();
            sort_hits(&mut want);
            want.truncate(k);
            assert_eq!(got, want);
        }
    }
}
