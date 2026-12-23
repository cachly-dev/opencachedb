//! Widerlegungstests der Kalibrierung: Bereich, Reihenfolge, wahre Haeufigkeiten, Textform.

use cortex_ltr::*;

const ALL: [(Method, Input); 4] = [
    (Method::Platt, Input::Raw),
    (Method::Platt, Input::Pool),
    (Method::Isotonic, Input::Raw),
    (Method::Isotonic, Input::Pool),
];

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[derive(Default)]
struct Data {
    score: Vec<f32>,
    relevant: Vec<bool>,
    groups: Vec<usize>,
    weight: Vec<f32>,
}

impl Data {
    /// Pools zu 40 Punkten in -4..4; relevant mit der Wahrscheinlichkeit `p(punkt)`.
    fn draw(pools: usize, seed: u64, p: impl Fn(f64) -> f64) -> Self {
        let (mut r, mut d) = (Rng(seed), Self::default());
        for _ in 0..pools {
            for _ in 0..40 {
                let s = r.unit() * 8.0 - 4.0;
                d.score.push(s as f32);
                d.relevant.push(r.unit() < p(s));
            }
            d.groups.push(d.score.len());
            d.weight.push(1.0);
        }
        d
    }

    fn fit(&self, m: Method, i: Input) -> Result<Calibrator, &'static str> {
        let (score, relevant) = (&self.score, &self.relevant);
        let (groups, weight) = (&self.groups, &self.weight);
        Calibrator::fit(
            &CalSet {
                score,
                relevant,
                groups,
                weight,
            },
            m,
            i,
        )
    }

    fn apply(&self, c: &Calibrator) -> Vec<f32> {
        let (mut all, mut out, mut from) = (vec![], vec![], 0);
        for &to in &self.groups {
            c.calibrate(&self.score[from..to], &mut out);
            all.extend(&out);
            from = to;
        }
        all
    }
}

fn logistic(s: f64) -> f64 {
    1.0 / (1.0 + (-(0.8 * s - 2.0)).exp())
}

/// Punkte, deren wahre Wahrscheinlichkeit bekannt ist: auf NEUEN Ziehungen stimmt die genannte Zahl.
#[test]
fn known_probabilities_are_recovered_on_fresh_data() {
    let step = |s: f64| if s < 0.0 { 0.05 } else { 0.6 };
    for (truth, m) in [
        (&logistic as &dyn Fn(f64) -> f64, Method::Platt),
        (&logistic, Method::Isotonic),
        (&step, Method::Isotonic),
    ] {
        let c = Data::draw(500, 7, truth).fit(m, Input::Raw).unwrap();
        let fresh = Data::draw(500, 99, truth);
        let p = fresh.apply(&c);
        let raw: Vec<f32> = fresh.score.iter().map(|s| 1.0 / (1.0 + (-s).exp())).collect();
        let (good, bad) = (ece(&p, &fresh.relevant, 10), ece(&raw, &fresh.relevant, 10));
        assert!(good < 0.02 && bad > 0.1, "{m:?}: {good} gegen {bad}");
        assert!(ece_equal_mass(&p, &fresh.relevant, 10) < 0.02);
        assert!(brier(&p, &fresh.relevant) < brier(&raw, &fresh.relevant));
        let ideal: Vec<f32> = fresh.score.iter().map(|&s| truth(s as f64) as f32).collect();
        assert!(brier(&p, &fresh.relevant) < brier(&ideal, &fresh.relevant) + 0.002);
    }
}

/// Fuer JEDE Eingabe endlich, in [0, 1] und nie gegen die Reihenfolge der Punkte.
#[test]
fn output_is_a_probability_and_keeps_the_order() {
    let d = Data::draw(50, 3, logistic);
    let odd = [
        f32::NAN,
        f32::NEG_INFINITY,
        f32::MIN,
        -1e9,
        -4.0,
        -0.0,
        0.0,
        1e-30,
        2.5,
        4.0,
        1e9,
        f32::MAX,
    ];
    for (m, i) in ALL {
        let c = d.fit(m, i).unwrap();
        let mut out = vec![9.0];
        c.calibrate(&[], &mut out);
        assert!(out.is_empty());
        for pool in [&odd[..], &[f32::NAN, f32::NAN], &[f32::INFINITY], &[3.0]] {
            c.calibrate(pool, &mut out);
            assert_eq!(out.len(), pool.len());
            assert!(out.iter().all(|p| (0.0..=1.0).contains(p)), "{m:?} {i:?} {out:?}");
        }
        c.calibrate(&odd, &mut out);
        assert!(out.windows(2).all(|w| w[0] <= w[1]), "{m:?} {i:?} {out:?}");
    }
}

/// Punkte ohne oder mit verkehrter Aussage: die Grundrate, keine umgedrehte Ordnung.
#[test]
fn useless_or_inverted_scores_give_the_base_rate() {
    let d = Data::draw(200, 5, |s| if s < 0.0 { 0.3 } else { 0.1 });
    let rate = d.relevant.iter().filter(|r| **r).count() as f32 / d.score.len() as f32;
    for m in [Method::Platt, Method::Isotonic] {
        let p = d.apply(&d.fit(m, Input::Raw).unwrap());
        assert!(p.windows(2).all(|w| (w[0] - w[1]).abs() < 0.02), "{m:?}");
        assert!((p[0] - rate).abs() < 0.02, "{m:?}: {} statt {rate}", p[0]);
    }
    // Vollstaendig trennbar: endlich und richtig herum.
    for seed in 1..30 {
        let d = Data::draw(20, seed * 7919, |s| if s < 0.0 { 0.0 } else { 1.0 });
        for (m, i) in ALL {
            let p = d.apply(&d.fit(m, i).unwrap());
            assert!(p.iter().all(|p| p.is_finite()));
            match (m, i) {
                // Die geglaetteten Ziele begrenzen die Steigung; daneben liegen nur Punkte nahe der Grenze.
                (Method::Platt, Input::Raw) => assert!(brier(&p, &d.relevant) < 0.02, "Saat {seed}"),
                // Unscharf ist nur der eine gemischte Vorblock (mindestens sqrt(n) Punkte) samt den halben
                // Nachbarn bis zu deren Schwerpunkten; alles andere ist genau 0 oder 1.
                (Method::Isotonic, Input::Raw) => {
                    let off = p
                        .iter()
                        .zip(&d.relevant)
                        .filter(|(p, r)| **p != f32::from(u8::from(**r)));
                    assert!(off.count() <= 3 * (p.len() as f64).sqrt() as usize, "Saat {seed}");
                }
                _ => {}
            }
        }
    }
}

#[test]
fn text_form_is_exact_and_damage_is_refused() {
    let d = Data::draw(50, 11, logistic);
    for (m, i) in ALL {
        let c = d.fit(m, i).unwrap();
        let text = c.to_text();
        assert_eq!(Calibrator::from_text(&text).unwrap(), c);
        let short: String = text.lines().take(2).map(|l| format!("{l}\n")).collect();
        for bad in [
            "",
            "cortex-ltr-calibrator 1",
            &short,
            &format!("{text}00\n"),
            &text.replace(" 1 ", " 2 "),
        ] {
            assert!(Calibrator::from_text(bad).is_err());
        }
    }
    let line = |v: f64| format!("{:016x}\n", v.to_bits());
    let of = |kind: &str, v: &[f64]| {
        let body: String = v.iter().map(|v| line(*v)).collect();
        Calibrator::from_text(&format!("cortex-ltr-calibrator 1 {kind} raw {}\n{body}", v.len()))
    };
    assert!(of("isotonic", &[0.0, 1.0, 0.2, 0.4]).is_ok());
    for bad in [
        &[0.0, 1.0, 0.4, 0.2][..],
        &[1.0, 0.0, 0.2, 0.4],
        &[0.0, 1.0, 0.2, 1.4],
        &[f64::NAN, 0.5],
        &[],
    ] {
        assert!(of("isotonic", bad).is_err(), "{bad:?}");
    }
    assert!(of("platt", &[1.0, 0.0]).is_ok());
    assert!(of("platt", &[-1.0, 0.0]).is_err(), "wuerde die Reihenfolge umdrehen");
}

#[test]
fn bad_sets_are_refused() {
    let d = Data::draw(5, 1, |_| 0.0);
    assert!(d.fit(Method::Platt, Input::Raw).is_err(), "nur eine Klasse");
    let mut d = Data::draw(5, 1, logistic);
    d.weight[0] = 0.0;
    assert!(d.fit(Method::Platt, Input::Raw).is_err());
    d.weight = vec![1.0; 4];
    assert!(d.fit(Method::Platt, Input::Raw).is_err());
    d.weight = vec![1.0; 5];
    d.groups[4] += 1;
    assert!(d.fit(Method::Isotonic, Input::Raw).is_err());
}

/// Von Hand gerechnet.
#[test]
fn error_measures_match_a_hand_calculation() {
    let (p, r) = ([0.1, 0.1, 0.9, 0.7], [false, true, true, false]);
    assert!((brier(&p, &r) - (0.01 + 0.81 + 0.01 + 0.49) / 4.0).abs() < 1e-6);
    // Zehn Faecher: {0,1; 0,1} mit einem Treffer, {0,9} mit einem, {0,7} ohne.
    assert!((ece(&p, &r, 10) - (0.8 + 0.1 + 0.7) / 4.0).abs() < 1e-6);
    assert!((ece_equal_mass(&p, &r, 2) - (0.8 + 0.6) / 4.0).abs() < 1e-6);
}

/// Ebenen bleiben eben, und Gleichstaende landen in einem Block, auch am Ende der Liste.
#[test]
fn plateaus_stay_flat_and_ties_stay_together() {
    let d = Data::draw(400, 3, |s| if s < 1.0 { 0.1 } else { 0.7 });
    let c = d.fit(Method::Isotonic, Input::Raw).unwrap();
    let mut p = vec![];
    c.calibrate(&[-3.0, -1.0, 0.7, 1.3, 2.0, 3.0], &mut p);
    assert!(p[..3].iter().all(|p| (p - 0.1).abs() < 0.05), "{p:?}");
    assert!(p[3..].iter().all(|p| (p - 0.7).abs() < 0.1), "{p:?}");

    // Nur zwei Werte: bei genug Beispielen genau ihre Haeufigkeiten.
    for low in [1, 5, 30, 70, 95, 99] {
        let score: Vec<f32> = (0..100).map(|i| if i < low { 0.0 } else { 1.0 }).collect();
        let relevant: Vec<bool> = (0..100).map(|i| i >= low && i % 2 == 1 || i == 0).collect();
        let (groups, weight) = (vec![100], vec![1.0]);
        let d = Data {
            score,
            relevant,
            groups,
            weight,
        };
        let p = d.apply(&d.fit(Method::Isotonic, Input::Raw).unwrap());
        assert!(p.iter().all(|p| (0.0..=1.0).contains(p)));
        if low == 30 {
            assert!((p[0] - 1.0 / 30.0).abs() < 1e-6 && (p[99] - 0.5).abs() < 1e-6, "{p:?}");
        }
    }
}
