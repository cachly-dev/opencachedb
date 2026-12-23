//! Konvexer Kalibrator: `P(i schlägt j) = σ(w·(f_i − f_j))`, L2-regularisiert, wahlweise `w ≥ 0`.
//!
//! Mit `l2 > 0` ist das Ziel streng konvex, das Optimum der Gewichte also eindeutig. `w ≥ 0`
//! heißt: Ein Merkmal, das nicht hilft, bekommt Gewicht 0, statt verkehrt herum mitzureden.
//!
//! **Lücke im reinen Bradley-Terry:** Paarvergleiche bestimmen nur Differenzen. `f + const`
//! ordnet gleich, also gibt es keine absolute Wahrscheinlichkeit und keine Enthaltung. Dafür
//! braucht es Anker: Vergleiche gegen „kein Beleg“ mit Punktwert `−bias`.

use crate::{ensure, Invalid};

#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub l2: f64,
    pub nonnegative: bool,
    /// Abbruch, wenn das KKT-Residuum darunter liegt.
    pub tolerance: f64,
    pub max_sweeps: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            l2: 1e-3,
            nonnegative: true,
            tolerance: 1e-7,
            max_sweeps: 20_000,
        }
    }
}

/// Lerndaten: Differenzen Sieger − Verlierer, dazu Anker mit absolutem Urteil.
#[derive(Debug, Clone)]
pub struct Comparisons {
    dim: usize,
    /// Zeilen der Breite `dim + 1`, schon mit dem Vorzeichen des Urteils; letzte Spalte: Bias.
    rows: Vec<f64>,
    anchored: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Calibrator {
    weights: Vec<f64>,
    bias: Option<f64>,
    /// Ob die Toleranz erreicht wurde.
    pub converged: bool,
}

impl Comparisons {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            rows: Vec::new(),
            anchored: false,
        }
    }

    fn check(&self, f: &[f32]) -> Result<(), Invalid> {
        ensure(f.len() == self.dim, "falsche Merkmalzahl")?;
        ensure(f.iter().all(|x| x.is_finite()), "Merkmal nicht endlich")
    }

    pub fn beats(&mut self, winner: &[f32], loser: &[f32]) -> Result<(), Invalid> {
        self.check(winner)?;
        self.check(loser)?;
        self.rows
            .extend(winner.iter().zip(loser).map(|(a, b)| f64::from(*a) - f64::from(*b)));
        self.rows.push(0.0);
        Ok(())
    }

    pub fn anchor(&mut self, features: &[f32], relevant: bool) -> Result<(), Invalid> {
        self.check(features)?;
        let sign = if relevant { 1.0 } else { -1.0 };
        self.rows.extend(features.iter().map(|x| sign * f64::from(*x)));
        self.rows.push(sign);
        self.anchored = true;
        Ok(())
    }

    /// Koordinatenabstieg mit der Schranke `σ' ≤ 1/4`: jeder Schritt senkt das Ziel.
    pub fn fit(&self, o: Options) -> Result<Calibrator, Invalid> {
        let width = self.dim + 1;
        ensure(!self.rows.is_empty(), "keine Vergleiche")?;
        ensure(
            o.l2.is_finite() && o.l2 > 0.0,
            "l2 muss > 0 sein, sonst ist das Optimum nicht eindeutig",
        )?;
        let n = (self.rows.len() / width) as f64;
        let mut w = vec![0f64; width];
        let mut margin = vec![0f64; self.rows.len() / width];
        let bound: Vec<f64> = (0..width)
            .map(|k| self.rows.iter().skip(k).step_by(width).map(|x| x * x).sum::<f64>() / (4.0 * n) + o.l2)
            .collect();
        let mut converged = false;
        for _ in 0..o.max_sweeps {
            let mut residual = 0f64;
            for k in 0..width {
                // Der Bias wird nicht regularisiert und darf jedes Vorzeichen haben.
                let bias = k == self.dim;
                if bias && !self.anchored {
                    continue;
                }
                let l2 = if bias { 0.0 } else { o.l2 };
                let grad = l2 * w[k]
                    - self
                        .rows
                        .iter()
                        .skip(k)
                        .step_by(width)
                        .zip(&margin)
                        .map(|(x, m)| x * sigmoid(-m))
                        .sum::<f64>()
                        / n;
                let mut next = w[k] - grad / bound[k];
                if o.nonnegative && !bias {
                    next = next.max(0.0);
                }
                let step = next - w[k];
                residual = residual.max((step * bound[k]).abs());
                if step != 0.0 {
                    w[k] = next;
                    for (m, x) in margin.iter_mut().zip(self.rows.iter().skip(k).step_by(width)) {
                        *m += step * x;
                    }
                }
            }
            if residual < o.tolerance {
                converged = true;
                break;
            }
        }
        let bias = w.pop().filter(|_| self.anchored);
        Ok(Calibrator {
            weights: w,
            bias,
            converged,
        })
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

impl Calibrator {
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Punktwert zum Ordnen; nur Differenzen bedeuten etwas.
    pub fn score(&self, f: &[f32]) -> f64 {
        assert_eq!(f.len(), self.weights.len());
        self.weights.iter().zip(f).map(|(w, x)| w * f64::from(*x)).sum()
    }

    pub fn beats(&self, a: &[f32], b: &[f32]) -> f64 {
        sigmoid(self.score(a) - self.score(b))
    }

    /// Absolute Wahrscheinlichkeit; `None` ohne Anker, weil sie dann nicht bestimmt ist.
    pub fn probability(&self, f: &[f32]) -> Option<f64> {
        self.bias.map(|b| sigmoid(self.score(f) + b))
    }
}
