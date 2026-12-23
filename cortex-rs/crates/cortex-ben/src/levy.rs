//! Modul 4a: Lévy-Ordnungskern. Reihenfolge und Rollen aus der Token-Ähnlichkeitsmatrix.
//!
//! Kosinus, MaxSim und Wasserstein sind (bei festen Tokenvektoren) blind für die Reihenfolge:
//! „A repariert B“ und „B repariert A“ sind dieselbe Tokenmenge. Liest man einen Text als Pfad
//! mit den Zuwächsen `x_1 … x_m`, ist der antisymmetrische Teil der zweiten Stufe seiner
//! Pfad-Signatur die Lévy-Fläche, der erste nicht-kommutative Term:
//!
//! ```text
//! A(x) = ½ Σ_{i<j} (x_i ⊗ x_j − x_j ⊗ x_i)
//! ⟨A(q), A(d)⟩ = ½ Σ_{i<j, k<l} (S_ik·S_jl − S_il·S_jk),   S_ik = ⟨q_i, d_k⟩
//! ```
//!
//! Die Doppelsumme über Paare von Paaren kostet mit laufenden Summen nur `O(m·n)`: zwei
//! Additionen und zwei Multiplikationen je Zelle der Matrix, die MaxSim ohnehin ausrechnet.
//! Die `d × d`-Matrix `A` entsteht nie. Bei `m = n = 2` ist der Kern das Plücker-Produkt
//! `⟨a∧b, c∧d⟩ = (a·c)(b·d) − (a·d)(b·c)`, siehe [`role_product`].
//!
//! Die Zutaten (Signaturkerne, äußere Algebra) sind bekannt. Neu ist hier nur die Anwendung.

use crate::{dot, ensure, Invalid};

/// Ähnlichkeitsmatrix Fragetoken × Dokumenttoken, wiederverwendbar.
#[derive(Debug, Clone, Default)]
pub struct Similarity {
    cols: usize,
    cells: Vec<f32>,
    above: Vec<f32>,
}

/// Gleichläufige und gegenläufige Masse aller Tokenpaare.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Order {
    pub concordant: f32,
    pub discordant: f32,
}

impl Order {
    /// `⟨A(q), A(d)⟩`.
    pub fn area(self) -> f32 {
        0.5 * (self.concordant - self.discordant)
    }

    /// `(C − D)/(C + D)` in [-1, 1] bei nichtnegativen Zellen (weiches Kendall-τ).
    /// `0`, wenn keine zwei Token zueinander passen: keine Aussage, nicht „halb richtig“.
    pub fn ratio(self) -> f32 {
        let mass = self.concordant + self.discordant;
        if mass > 1e-9 {
            ((self.concordant - self.discordant) / mass).clamp(-1.0, 1.0)
        } else {
            0.0
        }
    }
}

impl Similarity {
    pub fn fill(&mut self, q: &[f32], d: &[f32], dim: usize) -> Result<(), Invalid> {
        ensure(
            dim > 0 && q.len().is_multiple_of(dim) && d.len().is_multiple_of(dim),
            "Token passen nicht zur Dimension",
        )?;
        ensure(!q.is_empty() && !d.is_empty(), "keine Token")?;
        self.cols = d.len() / dim;
        self.cells.clear();
        for a in q.chunks_exact(dim) {
            self.cells.extend(d.chunks_exact(dim).map(|b| dot(a, b)));
        }
        Ok(())
    }

    /// Wie [`Similarity::fill`], wenn jedes Dokumenttoken höchstens zu einem Fragetoken passt: `hits` nennt je
    /// Spalte Zeile und Wert, alles andere ist 0.
    pub fn fill_hits(&mut self, rows: usize, hits: &[(usize, f32)]) -> Result<(), Invalid> {
        ensure(
            !hits.is_empty() && hits.iter().all(|h| h.0 < rows),
            "Treffer außerhalb der Frage",
        )?;
        self.cols = hits.len();
        self.cells.clear();
        self.cells.resize(rows * self.cols, 0.0);
        for (c, &(r, v)) in hits.iter().enumerate() {
            self.cells[r * self.cols + c] = v;
        }
        Ok(())
    }

    /// Beste Übereinstimmung je Fragetoken (die MaxSim-Summanden).
    pub fn row_max(&self) -> impl Iterator<Item = f32> + '_ {
        self.cells
            .chunks_exact(self.cols)
            .map(|r| r.iter().fold(f32::NEG_INFINITY, |m, x| if *x > m { *x } else { m }))
    }

    /// Zieht `floor` ab und kappt bei 0. Ohne das zählt das Grundrauschen aller Tokenpaare mit.
    pub fn sharpen(&mut self, floor: f32) {
        let scale = 1.0 / (1.0 - floor).max(1e-6);
        self.cells.iter_mut().for_each(|x| *x = ((*x - floor) * scale).max(0.0));
    }

    /// Ordnung zwischen Frage und dem Dokumentausschnitt `from..to`.
    pub fn order(&mut self, from: usize, to: usize) -> Order {
        let (from, to) = (from.min(self.cols), to.min(self.cols));
        let width = to.saturating_sub(from);
        // above[k]: Spaltensumme über alle früheren Fragetoken.
        self.above.clear();
        self.above.resize(width, 0.0);
        let mut total = 0f32;
        let mut o = Order {
            concordant: 0.0,
            discordant: 0.0,
        };
        if width == 0 {
            return o;
        }
        for row in self.cells.chunks_exact(self.cols) {
            let (mut left, mut sum) = (0f32, 0f32);
            for (s, above) in row[from..to].iter().zip(&mut self.above) {
                o.concordant += s * left;
                o.discordant += s * (total - left - *above);
                left += *above;
                *above += s;
                sum += s;
            }
            total += sum;
        }
        o
    }
}

/// Vorzeichenbehaftete Rollenübereinstimmung zweier Aussagen `(Subjekt, Objekt)`:
/// `+` gleiche Rollen, `−` vertauschte, `0` ohne Aussage. Vier Skalarprodukte.
pub fn role_product(q: (&[f32], &[f32]), d: (&[f32], &[f32])) -> f32 {
    dot(q.0, d.0) * dot(q.1, d.1) - dot(q.0, d.1) * dot(q.1, d.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hits_give_the_same_matrix_as_one_hot_vectors() {
        let hits = [(1, 1.0), (0, 0.6), (2, 1.0), (1, 0.6)];
        let (mut q, mut d) = (vec![0.0; 9], vec![0.0; 12]);
        (0..3).for_each(|i| q[i * 4] = 1.0);
        hits.iter().enumerate().for_each(|(c, &(r, v))| d[c * 3 + r] = v);
        let (mut a, mut b) = (Similarity::default(), Similarity::default());
        a.fill(&q, &d, 3).unwrap();
        b.fill_hits(3, &hits).unwrap();
        assert_eq!((a.cols, &a.cells), (b.cols, &b.cells));
        assert_eq!(a.order(0, 4), b.order(0, 4));
        assert!(b.fill_hits(3, &[]).is_err() && b.fill_hits(3, &[(3, 1.0)]).is_err());
    }
}
