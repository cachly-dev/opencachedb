//! Modul 1: Entailment-Kegel im Lorentz-Modell, `x = (cosh r, sinh r · u)`.
//!
//! Kleiner Radius heißt allgemein, großer heißt speziell. Diese Bedeutung muss ein Encoder
//! gelernt haben. Bei gleichen Radien ordnet der Kegel exakt wie der Kosinus.
//!
//! **Numerik.** Die Lehrbuchform `cos θ = (y₀ − c·x₀) / (√(x₀²−1)·√(c²−1))` genügt in f32 bei
//! üblichen Winkeln. Zeigen Frage und Dokument fast in dieselbe Richtung, löschen sich die
//! großen Terme aus und sie versagt, also gerade bei Eltern-Kind-Paaren (`tests/saetze.rs`
//! prüft beides). Hier steht dieselbe Größe umgestellt. Mit `g = e^{r_y − r_x}` und `h = 1 − u·v = ‖u−v‖²/2`:
//!
//! ```text
//! δ = c − 1 = (g−1)²/(2g) + sinh r_x · sinh r_y · h
//! cos θ     = ( (g − 1/g)/2 − cosh r_x · sinh r_y · h ) / √(δ(δ+2))
//! ```

use crate::math::{dot, sq_dist};
use crate::{ensure, Invalid};

/// Größter Radius; darüber liefe `δ²` in f32 über.
pub const MAX_RADIUS: f32 = 16.0;

#[derive(Debug, Clone, Copy)]
struct Radial {
    exp: f32,
    sinh: f32,
}

/// Dokumentpunkte, Richtungen am Stück.
#[derive(Debug, Clone)]
pub struct ConeBank {
    dim: usize,
    kappa: f32,
    dirs: Vec<f32>,
    radial: Vec<Radial>,
}

/// Geometrie eines Paares (Frage als Kegelspitze, Dokument als Punkt).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConeScore {
    /// `[cos ψ − cos θ]₊`: 0 innerhalb des Kegels. Asymmetrisch, keine Metrik.
    pub energy: f32,
    /// `cos θ` ohne Abschneiden: trennt auch innerhalb des Kegels.
    pub cos_theta: f32,
    /// `c − 1 = cosh(Abstand) − 1`: ordnet wie der hyperbolische Abstand.
    pub delta: f32,
}

impl ConeBank {
    /// `kappa > 0` bestimmt die Öffnung: `sin ψ = kappa / sinh r`.
    pub fn new(dim: usize, kappa: f32) -> Result<Self, Invalid> {
        ensure(dim > 0, "dim muss > 0 sein")?;
        ensure(kappa.is_finite() && kappa > 0.0, "kappa muss > 0 sein")?;
        ensure(kappa.asinh() < MAX_RADIUS, "kappa zu gross")?;
        Ok(Self {
            dim,
            kappa,
            dirs: Vec::new(),
            radial: Vec::new(),
        })
    }

    /// Kleinster Radius, für den der Kegel definiert ist.
    pub fn min_radius(&self) -> f32 {
        self.kappa.asinh()
    }

    fn check(&self, dir: &[f32], r: f32) -> Result<(), Invalid> {
        ensure(dir.len() == self.dim, "falsche Dimension")?;
        ensure((dot(dir, dir) - 1.0).abs() < 1e-3, "Richtung muss Laenge 1 haben")?;
        ensure(
            r >= self.min_radius() && r <= MAX_RADIUS,
            "Radius ausserhalb [asinh kappa, 16]",
        )
    }

    pub fn push(&mut self, dir: &[f32], r: f32) -> Result<(), Invalid> {
        self.check(dir, r)?;
        self.dirs.extend_from_slice(dir);
        self.radial.push(Radial {
            exp: r.exp(),
            sinh: r.sinh(),
        });
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.radial.len()
    }

    pub fn is_empty(&self) -> bool {
        self.radial.is_empty()
    }

    /// Nutzdaten in Bytes: `4·dim + 8` je Dokument.
    pub fn bytes(&self) -> usize {
        size_of_val(&self.dirs[..]) + size_of_val(&self.radial[..])
    }

    /// Bewertet alle Dokumente gegen den Kegel der Frage; `out` wird ersetzt.
    pub fn score(&self, dir: &[f32], r: f32, out: &mut Vec<ConeScore>) -> Result<(), Invalid> {
        self.check(dir, r)?;
        let (exp, sinh, cosh) = (r.exp(), r.sinh(), r.cosh());
        let sin_psi = (self.kappa / sinh).min(1.0);
        let cos_psi = (1.0 - sin_psi * sin_psi).sqrt();
        out.clear();
        out.extend(self.dirs.chunks_exact(self.dim).zip(&self.radial).map(|(v, d)| {
            let h = 0.5 * sq_dist(dir, v);
            let g = d.exp / exp;
            let delta = (g - 1.0) * (g - 1.0) / (2.0 * g) + sinh * d.sinh * h;
            if delta <= 0.0 {
                // Spitze selbst: der Winkel ist nicht definiert, E(x, x) = 0 per Festlegung.
                return ConeScore {
                    energy: 0.0,
                    cos_theta: 1.0,
                    delta: 0.0,
                };
            }
            let num = 0.5 * (g - 1.0 / g) - cosh * d.sinh * h;
            let cos_theta = (num / (delta.sqrt() * (delta + 2.0).sqrt())).clamp(-1.0, 1.0);
            ConeScore {
                energy: (cos_psi - cos_theta).max(0.0),
                cos_theta,
                delta,
            }
        }));
        Ok(())
    }
}
