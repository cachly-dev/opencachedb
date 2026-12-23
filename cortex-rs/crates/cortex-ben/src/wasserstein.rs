//! Modul 3: lokale Sliced-Wasserstein-Distanz (W1) zwischen Fragetoken und Dokumentfenstern.
//!
//! Je Richtung wird auf eine Zahl projiziert; dort ist optimaler Transport Sortieren. Das
//! Fenster ist so breit wie die Frage (bei kürzeren Dokumenten das ganze Dokument), sonst
//! bestrafte balancierter Transport jeden zusätzlichen Satz. Innerhalb des Fensters ist der
//! Wert **exakt** unempfindlich gegen Umordnen.

use crate::math::{dot, l1_dist, Rng};
use crate::{ensure, Invalid};

/// Feste Projektionsrichtungen, blockweise orthogonal (kleinere Streuung als unabhängige).
#[derive(Debug, Clone)]
pub struct Slices {
    dim: usize,
    dirs: Vec<f32>,
}

/// Projizierte Token, je Richtung eine Zeile. Fragen zeilenweise sortiert, Dokumente in Textfolge.
#[derive(Debug, Clone)]
pub struct Projected {
    tokens: usize,
    rows: Vec<f32>,
}

impl Projected {
    pub fn bytes(&self) -> usize {
        size_of_val(&self.rows[..])
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalMatch {
    pub distance: f32,
    /// Erstes Token des besten Fensters.
    pub start: usize,
    pub len: usize,
}

/// Wiederverwendbare Puffer; danach allokiert [`Slices::local`] nichts mehr.
#[derive(Debug, Default)]
pub struct Scratch {
    sorted: Vec<f32>,
    cost: Vec<f32>,
}

impl Slices {
    pub fn new(dim: usize, count: usize, seed: u64) -> Result<Self, Invalid> {
        ensure(dim > 0 && count > 0, "dim und count muessen > 0 sein")?;
        let mut rng = Rng(seed);
        let mut dirs: Vec<f32> = Vec::with_capacity(dim * count);
        for k in 0..count {
            let block = k / dim * dim * dim;
            loop {
                let mut v = rng.direction(dim);
                // Zweimal Gram-Schmidt: einmal verliert in f32 die Orthogonalität.
                for _ in 0..2 {
                    for u in dirs[block..].chunks_exact(dim) {
                        let p = dot(u, &v);
                        v.iter_mut().zip(u).for_each(|(x, y)| *x -= p * y);
                    }
                }
                if dot(&v, &v) > 1e-6 && crate::normalize(&mut v) {
                    dirs.extend_from_slice(&v);
                    break;
                }
            }
        }
        Ok(Self { dim, dirs })
    }

    fn project(&self, tokens: &[f32]) -> Result<Projected, Invalid> {
        ensure(
            !tokens.is_empty() && tokens.len().is_multiple_of(self.dim),
            "Token passen nicht zur Dimension",
        )?;
        ensure(tokens.iter().all(|x| x.is_finite()), "Token nicht endlich")?;
        let rows = self
            .dirs
            .chunks_exact(self.dim)
            .flat_map(|u| tokens.chunks_exact(self.dim).map(move |t| dot(u, t)))
            .collect();
        Ok(Projected {
            tokens: tokens.len() / self.dim,
            rows,
        })
    }

    pub fn document(&self, tokens: &[f32]) -> Result<Projected, Invalid> {
        self.project(tokens)
    }

    pub fn query(&self, tokens: &[f32]) -> Result<Projected, Invalid> {
        let mut p = self.project(tokens)?;
        p.rows
            .chunks_exact_mut(p.tokens)
            .for_each(|r| r.sort_unstable_by(f32::total_cmp));
        Ok(p)
    }

    /// Bestes Fenster; Fensteranfänge im Abstand `stride`, das letzte Fenster ist immer dabei.
    pub fn local(&self, q: &Projected, d: &Projected, stride: usize, s: &mut Scratch) -> LocalMatch {
        let len = q.tokens.min(d.tokens);
        let (stride, last) = (stride.max(1), d.tokens - len);
        let start_of = |w: usize| (w * stride).min(last);
        let windows = last.div_ceil(stride) + 1;
        s.cost.clear();
        s.cost.resize(windows, 0.0);
        for (qr, dr) in q.rows.chunks_exact(q.tokens).zip(d.rows.chunks_exact(d.tokens)) {
            s.sorted.clear();
            s.sorted.extend_from_slice(&dr[..len]);
            s.sorted.sort_unstable_by(f32::total_cmp);
            for w in 0..windows {
                if w > 0 {
                    for at in start_of(w - 1)..start_of(w) {
                        replace(&mut s.sorted, dr[at], dr[at + len]);
                    }
                }
                s.cost[w] += if len == q.tokens {
                    l1_dist(qr, &s.sorted) / len as f32
                } else {
                    w1(qr, &s.sorted)
                };
            }
        }
        let best = (1..windows).fold(0, |b, w| if s.cost[w] < s.cost[b] { w } else { b });
        LocalMatch {
            distance: s.cost[best] / (self.dirs.len() / self.dim) as f32,
            start: start_of(best),
            len,
        }
    }
}

/// Tauscht in einer sortierten Folge `old` gegen `new`.
fn replace(v: &mut [f32], old: f32, new: f32) {
    let mut i = v.partition_point(|x| x.total_cmp(&old).is_lt()).min(v.len() - 1);
    while i + 1 < v.len() && v[i + 1] < new {
        v[i] = v[i + 1];
        i += 1;
    }
    while i > 0 && v[i - 1] > new {
        v[i] = v[i - 1];
        i -= 1;
    }
    v[i] = new;
}

/// W1 zweier sortierter Stichproben beliebiger Größe über die Quantilfunktionen.
pub fn w1(a: &[f32], b: &[f32]) -> f32 {
    let (n, m) = (a.len(), b.len());
    if n == 0 || m == 0 {
        return f32::INFINITY;
    }
    // Masse in Einheiten von 1/(n·m), damit keine Rundung die Kopplung verschiebt.
    let (mut i, mut j, mut left_a, mut left_b, mut sum) = (0, 0, m, n, 0f64);
    while i < n && j < m {
        let step = left_a.min(left_b);
        sum += step as f64 * f64::from((a[i] - b[j]).abs());
        left_a -= step;
        left_b -= step;
        if left_a == 0 {
            i += 1;
            left_a = m;
        }
        if left_b == 0 {
            j += 1;
            left_b = n;
        }
    }
    (sum / (n * m) as f64) as f32
}
