//! BM25+ ueber einen [`Corpus`], fuer Einbettungen ohne eigene Abrufschicht (`crates/ben-ffi`).
//!
//! Gleiche Formel und gleiche Zahlen wie `api/internal/ben` (`bm25`), das ohne Rust auskommen muss. Ohne Index: jede
//! Frage liest alle Woerter der gefragten Texte.

use crate::features::{Candidate, Corpus};
use crate::text::for_each_word;
use std::collections::HashMap;

const K1: f64 = 1.2;
const B: f64 = 0.75;
const DELTA: f64 = 1.0;

impl Corpus {
    /// Kandidaten fuer [`Corpus::features`], absteigend nach BM25+, bei Gleichstand in der gegebenen Reihenfolge.
    ///
    /// Mit `units` genau diese Einheiten, auch die ohne Treffer (Punkt 0). Mit `None` die besten `k` des Bestands, nur
    /// mit Treffer. Panik, wenn eine Einheit nicht in diesem Korpus steht.
    pub fn retrieve(&self, query: &str, units: Option<&[u32]>, k: usize) -> Vec<Candidate> {
        // Wort -> Platz in der Folge der Frage. In dieser Folge und in `f32` wird addiert, wie in Go: sonst wichen die
        // Punkte im letzten Bit ab, und ein Gleichstand fiele anders aus.
        let mut place: HashMap<u32, usize> = HashMap::new();
        for_each_word(query, |w| {
            if let Some(&t) = self.terms.get(&w.hash) {
                let next = place.len();
                place.entry(t).or_insert(next);
            }
        });
        let mut idf = vec![0.0f64; place.len()];
        place
            .iter()
            .for_each(|(&t, &i)| idf[i] = self.idf(self.df[t as usize]) as f64);
        let words: usize = self.units.iter().map(|u| u.seq.len()).sum();
        let mean = words.max(1) as f64 / self.units.len().max(1) as f64;
        let mut tf = vec![0u32; idf.len()];
        let mut score = |unit: u32| {
            let seq = &self.units[unit as usize].seq;
            tf.fill(0);
            seq.iter().filter_map(|t| place.get(t)).for_each(|&i| tf[i] += 1);
            let norm = 1.0 - B + B * seq.len() as f64 / mean;
            let hits = idf.iter().zip(&tf).filter(|(_, &n)| n > 0);
            let base = hits.fold(0.0f32, |sum, (idf, &n)| {
                let n = n as f64;
                sum + (idf * (n * (K1 + 1.0) / (n + K1 * norm) + DELTA)) as f32
            });
            Candidate { unit, base }
        };
        let best = |a: &Candidate, b: &Candidate| b.base.total_cmp(&a.base);
        match units {
            Some(u) => {
                let mut out: Vec<Candidate> = u.iter().map(|&u| score(u)).collect();
                out.sort_by(best);
                out
            }
            None if idf.is_empty() => Vec::new(),
            None => {
                let mut out: Vec<Candidate> = (0..self.units.len() as u32)
                    .map(score)
                    .filter(|c| c.base > 0.0)
                    .collect();
                let order = |a: &Candidate, b: &Candidate| best(a, b).then(a.unit.cmp(&b.unit));
                if out.len() > k {
                    out.select_nth_unstable_by(k, order);
                    out.truncate(k);
                }
                out.sort_unstable_by(order);
                out
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{Corpus, UnitMeta};

    fn corpus(texts: &[&str]) -> Corpus {
        let mut c = Corpus::new();
        texts.iter().for_each(|t| {
            c.push(t, UnitMeta::default());
        });
        c
    }

    #[test]
    fn the_score_is_the_formula() {
        let c = corpus(&["red fox red", "blue fox", "green"]);
        let hit = c.retrieve("red fox red", None, 9);
        assert_eq!(hit.iter().map(|h| h.unit).collect::<Vec<_>>(), [0, 1]);
        // Mittlere Laenge 2; red: df 1, tf 2; fox: df 2, tf 1; Laenge 3.
        let idf = |df: f64| (1.0 + (3.0 - df + 0.5) / (df + 0.5)).ln();
        let norm = 1.2 * (0.25 + 0.75 * 3.0 / 2.0);
        let want = idf(1.0) * (2.0 * 2.2 / (2.0 + norm) + 1.0) + idf(2.0) * (2.2 / (1.0 + norm) + 1.0);
        assert!((hit[0].base as f64 - want).abs() < 1e-6, "{} {want}", hit[0].base);
    }

    #[test]
    fn a_cut_keeps_the_best_and_given_units_are_all_returned() {
        let texts: Vec<String> = (0..40).map(|i| format!("fox {}", "word ".repeat(i))).collect();
        let c = corpus(&texts.iter().map(String::as_str).collect::<Vec<_>>());
        let units = |v: Vec<crate::Candidate>| v.iter().map(|h| h.unit).collect::<Vec<_>>();
        assert_eq!(units(c.retrieve("fox", None, 3)), [0, 1, 2]);
        assert_eq!(units(c.retrieve("fox", Some(&[9, 4, 7]), 3)), [4, 7, 9]);
        assert_eq!(
            units(c.retrieve("quux", Some(&[9, 4, 7]), 3)),
            [9, 4, 7],
            "ohne Treffer wie gegeben"
        );
        assert!(c.retrieve("quux", None, 3).is_empty());
        assert!(corpus(&[]).retrieve("fox", None, 3).is_empty());
    }
}
