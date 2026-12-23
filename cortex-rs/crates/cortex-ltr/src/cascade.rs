//! Zweistufige Kaskade nach Abstand.
//!
//! Stufe 1 liest nur die Kandidaten selbst ([`Corpus::quick_features`]) und ordnet mit einem bilinearen Modell.
//! Liegt der Erste mindestens [`Cascade::threshold`] vor dem Zweiten, ist das die Antwort. Sonst rechnet Stufe 2
//! alle 32 Merkmale und uebergibt sie dem Aufrufer: GBDT, Rueckmeldungen aus dem Betrieb oder beides.
//!
//! Der Abstand sagt nur etwas ueber den Ersten. Was die Abkuerzung auf den Plaetzen dahinter kostet, begrenzt
//! erst [`calibrate`], und zwar im Mittel ueber Fragen wie die der Kalibrierung, nicht fuer die einzelne Frage.

use crate::features::{Candidate, Corpus, Depth, Scratch};
use crate::Bilinear;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Quick,
    Deep,
}

/// Abstand zwischen bestem und zweitbestem Punkt. Ein einziger Kandidat hat keinen Zweiten: unendlich.
/// Kein Kandidat oder ein Punkt, der keine Zahl ist: NaN, und das ist nie genug Abstand.
pub fn margin(scores: &[f32]) -> f32 {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &s in scores {
        if s.is_nan() {
            return f32::NAN;
        }
        if s > a {
            (a, b) = (s, a);
        } else if s > b {
            b = s;
        }
    }
    a - b
}

/// Kleinste Schwelle, bei der die Abkuerzung im Mittel hoechstens `max_loss` kostet.
///
/// Je Frage der Abstand aus Stufe 1 und die Einbusse, wenn man dort aufhoert (Guete von Stufe 2 minus Guete von
/// Stufe 1; negativ, wo Stufe 1 besser ist). Die Fragen duerfen nicht aus dem Training des Modells stammen, sonst
/// sind die Abstaende zu gross. `f32::INFINITY` heisst: nie abkuerzen.
pub fn calibrate(samples: &[(f32, f32)], max_loss: f32) -> f32 {
    let mut v: Vec<(f32, f32)> = samples.iter().copied().filter(|s| !s.0.is_nan()).collect();
    v.sort_by(|a, b| b.0.total_cmp(&a.0));
    let allowed = f64::from(max_loss) * samples.len() as f64;
    let (mut lost, mut best) = (0.0, f32::INFINITY);
    for (i, &(m, loss)) in v.iter().enumerate() {
        lost += f64::from(loss);
        // Fragen mit gleichem Abstand gehen nur zusammen.
        if v.get(i + 1).is_none_or(|n| n.0 != m) && lost <= allowed {
            best = m;
        }
    }
    best
}

/// Schwelle fuer ein Zeitbudget statt fuer Guete: hoechstens der Anteil `share` dieser Abstaende liegt darunter.
pub fn threshold_for(margins: &[f32], share: f32) -> f32 {
    let mut v: Vec<f32> = margins.iter().copied().filter(|m| !m.is_nan()).collect();
    v.sort_by(f32::total_cmp);
    let at = (v.len() as f64 * f64::from(share.clamp(0.0, 1.0))) as usize;
    v.get(at).copied().unwrap_or(f32::INFINITY)
}

#[derive(Debug, Clone, PartialEq)]
pub struct Cascade {
    /// Trainiert auf [`Corpus::quick_features`].
    pub quick: Bilinear,
    /// Aus [`calibrate`] oder [`threshold_for`]. 0 nimmt immer Stufe 1, unendlich praktisch immer Stufe 2.
    pub threshold: f32,
}

impl Cascade {
    /// Schreibt je Kandidat einen Punkt nach `out`, wie [`Corpus::features`] in der Reihenfolge von `cands`.
    /// `deep` bekommt alle Merkmale und schreibt seine Punkte in den leeren Puffer. `x` ist nur Arbeitsspeicher.
    pub fn score(
        &self,
        corpus: &Corpus,
        query: &str,
        cands: &[Candidate],
        (s, x): (&mut Scratch, &mut Vec<f32>),
        out: &mut Vec<f32>,
        deep: impl FnOnce(&[f32], &mut Vec<f32>),
    ) -> Stage {
        corpus.fill(query, cands, s, x, Depth::Quick);
        self.quick.score(x, out);
        if margin(out) >= self.threshold {
            return Stage::Quick;
        }
        corpus.fill(query, cands, s, x, Depth::AfterQuick);
        out.clear();
        deep(x, out);
        assert_eq!(out.len(), cands.len(), "Stufe 2 muss jeden Kandidaten bewerten");
        Stage::Deep
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{train_bilinear, BilinearParams, TrainSet, UnitMeta, N_FEATURES};

    #[test]
    fn margin_of_odd_inputs() {
        assert_eq!(margin(&[1.0, 4.0, 3.0]), 1.0);
        assert_eq!(margin(&[2.0, 2.0]), 0.0);
        assert_eq!(margin(&[2.0]), f32::INFINITY);
        assert!(margin(&[]).is_nan());
        assert!(margin(&[1.0, f32::NAN, 9.0]).is_nan());
        assert!(margin(&[f32::INFINITY, f32::INFINITY]).is_nan());
    }

    #[test]
    fn calibration_keeps_its_promise() {
        let v = [(5.0, 0.0), (4.0, 0.0), (3.0, 1.0), (2.0, -1.0), (1.0, 1.0), (1.0, 1.0)];
        assert_eq!(calibrate(&v, 0.0), 2.0, "der Verlust bei 3 wird bei 2 ausgeglichen");
        assert_eq!(calibrate(&v[..3], 0.0), 4.0);
        assert_eq!(calibrate(&v, 0.2), 2.0, "gleiche Abstaende werden nicht getrennt");
        assert_eq!(calibrate(&v, 1.0), 1.0);
        assert_eq!(calibrate(&[(9.0, 1.0)], 0.5), f32::INFINITY);
        assert_eq!(calibrate(&[(f32::NAN, 0.0)], 1.0), f32::INFINITY);
        assert_eq!(calibrate(&[], 1.0), f32::INFINITY);
    }

    #[test]
    fn threshold_for_a_share() {
        let v: Vec<f32> = (0..100).rev().map(|i| i as f32).collect();
        for (share, deep) in [(0.0, 0), (0.25, 25), (1.0, 100), (7.0, 100)] {
            let t = threshold_for(&v, share);
            assert_eq!(v.iter().filter(|m| **m < t).count(), deep);
        }
        assert_eq!(threshold_for(&[], 0.5), f32::INFINITY);
    }

    #[test]
    fn deep_stage_runs_only_below_the_threshold_and_sees_the_full_features() {
        let mut c = Corpus::new();
        for t in ["a grey cat in Berlin", "the name of the cat", "Mimi", "fine weather"] {
            c.push(t, UnitMeta::default());
        }
        let cands: Vec<Candidate> = (0..4)
            .map(|u| Candidate {
                unit: u,
                base: 4.0 - u as f32,
            })
            .collect();
        let (mut s, mut x, mut out) = (Scratch::default(), vec![], vec![]);
        let q = "grey cat Berlin";
        c.quick_features(q, &cands, &mut s, &mut x);
        let set = TrainSet {
            x: &x,
            n_features: N_FEATURES,
            gain: &[1.0, 0.0, 0.0, 0.0],
            groups: &[4],
            weight: &[1.0],
        };
        let quick = train_bilinear(
            &set,
            &BilinearParams {
                epochs: 200,
                ..Default::default()
            },
        );
        let mut want = Vec::new();
        quick.score(&x, &mut want);
        let m = margin(&want);
        assert!(m > 0.0);

        let at = |threshold| Cascade {
            quick: quick.clone(),
            threshold,
        };
        let never = |_: &[f32], _: &mut Vec<f32>| panic!("Stufe 2 trotz klarem Abstand");
        assert_eq!(
            at(m).score(&c, q, &cands, (&mut s, &mut x), &mut out, never),
            Stage::Quick
        );
        assert_eq!(out, want);

        let mut full = Vec::new();
        c.features(q, &cands, &mut Scratch::default(), &mut full);
        let deep = |x: &[f32], out: &mut Vec<f32>| {
            assert_eq!(x, full);
            assert!(out.is_empty());
            out.extend([1.0, 2.0, 3.0, 4.0]);
        };
        let stage = at(m * 1.01).score(&c, q, &cands, (&mut s, &mut x), &mut out, deep);
        assert_eq!((stage, &out[..]), (Stage::Deep, &[1.0, 2.0, 3.0, 4.0][..]));
        // Ohne Kandidaten gibt es keinen Abstand; Stufe 2 entscheidet, was das heisst.
        let stage = at(0.0).score(&c, q, &[], (&mut s, &mut x), &mut out, |_, _| ());
        assert_eq!((stage, out.len()), (Stage::Deep, 0));
    }
}
