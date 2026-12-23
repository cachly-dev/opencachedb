//! Lernen von einem grossen Lehrer (Cross-Encoder oder Sprachmodell), das zur Abfragezeit nicht gebraucht wird.
//!
//! Das Ziel je Frage ist eine Verteilung ueber ihre Kandidaten:
//!
//! ```text
//! y = gold·Urteil/Σ Urteil + (1 - gold)·Mittel_t softmax(z_t / temperature)
//! ```
//!
//! `z_t` sind die Punkte des Lehrers `t`, im Pool auf Mittel 0 und Streuung 1 gebracht: Lehrer mit verschiedenen
//! Skalen zaehlen gleich viel. [`crate::train_bilinear`] lernt `y` mit der listenweisen Kreuzentropie. Die schweren
//! falschen Treffer stehen schon im Pool, sie kommen aus demselben Abruf wie im Betrieb.

use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistillParams {
    /// Anteil der Urteile am Ziel, 0..1. Der Rest kommt vom Lehrer.
    pub gold: f32,
    /// Klein: nur die ersten Plaetze des Lehrers zaehlen.
    pub temperature: f32,
}

impl Default for DistillParams {
    fn default() -> Self {
        Self {
            gold: 0.5,
            temperature: 0.25,
        }
    }
}

/// Weiche Gewinne einer Frage, Summe 1, fuer [`crate::TrainSet::gain`].
///
/// Fehlt eine Quelle (kein Lehrer, oder kein Beleg im Pool), bekommt die andere das ganze Gewicht. `None`, wenn
/// beide fehlen, eine Laenge nicht passt oder eine Zahl nicht endlich ist: die Frage taugt nicht zum Lernen.
pub fn soft_gains(gold: &[bool], teachers: &[&[f32]], p: DistillParams) -> Option<Vec<f32>> {
    let n = gold.len();
    let ok = (0.0..=1.0).contains(&p.gold) && p.temperature > 0.0 && p.temperature.is_finite();
    if !ok
        || n == 0
        || teachers
            .iter()
            .any(|t| t.len() != n || t.iter().any(|v| !v.is_finite()))
    {
        return None;
    }
    let hits = gold.iter().filter(|g| **g).count();
    let share = match (hits, teachers.len()) {
        (0, 0) => return None,
        (0, _) => 0.0,
        (_, 0) => 1.0,
        _ => p.gold,
    };
    let mut y: Vec<f32> = gold
        .iter()
        .map(|&g| if g { share / hits as f32 } else { 0.0 })
        .collect();
    for t in teachers {
        let mean = t.iter().sum::<f32>() / n as f32;
        let std = (t.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n as f32).sqrt();
        let k = 1.0 / (std.max(1e-6) * p.temperature);
        let top = t.iter().copied().fold(f32::MIN, f32::max);
        let e: Vec<f32> = t.iter().map(|v| ((v - top) * k).exp()).collect();
        let sum = e.iter().sum::<f32>() * teachers.len() as f32;
        y.iter_mut().zip(&e).for_each(|(y, e)| *y += (1.0 - share) * e / sum);
    }
    Some(y)
}

/// Texte, die in beiden Mengen stehen, ohne Ruecksicht auf Gross- und Kleinschreibung und Leerraum. Fuer die Probe,
/// dass keine Testfrage im Training steht; das Ergebnis muss leer sein.
pub fn overlap<'a>(train: impl IntoIterator<Item = &'a str>, test: impl IntoIterator<Item = &'a str>) -> Vec<&'a str> {
    let norm = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    let test: HashSet<String> = test.into_iter().map(norm).collect();
    train.into_iter().filter(|s| test.contains(&norm(s))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f32], b: &[f32]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5)
    }

    #[test]
    fn mixes_judgement_and_teacher_and_ignores_the_teachers_scale() {
        let p = DistillParams {
            gold: 0.5,
            temperature: 1.0,
        };
        let gold = [true, false, false];
        let y = soft_gains(&gold, &[&[0.0, 2.0, 1.0]], p).unwrap();
        assert!((y.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(y[1] > y[2] && y[2] > 0.0 && y[0] > 0.5);
        assert!(close(&y, &soft_gains(&gold, &[&[-7.0, 193.0, 93.0]], p).unwrap()));
        // Ein zweiter Lehrer, der umgekehrt ordnet, hebt den ersten auf.
        let both = soft_gains(&[false; 3], &[&[0.0, 1.0, 2.0], &[2.0, 1.0, 0.0]], p).unwrap();
        assert!((both[0] - both[2]).abs() < 1e-5);
    }

    #[test]
    fn a_missing_source_leaves_its_weight_to_the_other() {
        let p = DistillParams::default();
        assert_eq!(soft_gains(&[true, true, false], &[], p).unwrap(), [0.5, 0.5, 0.0]);
        let y = soft_gains(&[false, false], &[&[1.0, 0.0]], p).unwrap();
        assert!((y[0] + y[1] - 1.0).abs() < 1e-5 && y[0] > y[1]);
        assert!(soft_gains(&[false, false], &[], p).is_none());
        assert!(soft_gains(&[true, false], &[&[1.0]], p).is_none());
        assert!(soft_gains(&[true, false], &[&[1.0, f32::NAN]], p).is_none());
        // Ein Lehrer ohne Meinung: gleichverteilt, keine Division durch null.
        assert!(close(&soft_gains(&[false; 2], &[&[3.0, 3.0]], p).unwrap(), &[0.5, 0.5]));
    }

    #[test]
    fn overlap_sees_through_case_and_spacing() {
        assert_eq!(overlap(["What  is X?", "new"], ["what is x?"]), ["What  is X?"]);
        assert!(overlap(["a"], ["b"]).is_empty());
    }
}
