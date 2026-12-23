//! Teilvektoren: der Schaetzer trifft den Kosinus, MaxSim findet den richtigen Abschnitt, Unsinn wird abgelehnt.
use cortex_ltr::*;

const D: usize = 384;

struct Rnd(u64);
impl Rnd {
    fn unif(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as f32 / (1u64 << 31) as f32
    }
    fn vec(&mut self) -> Vec<f32> {
        (0..D).map(|_| (0..6).map(|_| self.unif()).sum::<f32>() - 3.0).collect()
    }
}

fn mix(a: &[f32], b: &[f32], k: f32) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| k * x + (1.0 - k) * y).collect()
}

fn cos(a: &[f32], b: &[f32]) -> f32 {
    let d = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    d(a, b) / (d(a, a) * d(b, b)).sqrt()
}

fn corpus(sessions: &[u32]) -> Corpus {
    let mut c = Corpus::new();
    for &session in sessions {
        c.push(
            "wort",
            UnitMeta {
                session,
                ..Default::default()
            },
        );
    }
    c
}

fn pool(n: u32) -> Vec<Candidate> {
    (0..n).map(|unit| Candidate { unit, base: 1.0 }).collect()
}

/// Mittlerer Fehler von `mv_max` gegen den echten Kosinus, Texte und Frage um eine gemeinsame Richtung verteilt.
fn error(centred: bool) -> (f32, f32) {
    let mut r = Rnd(7);
    let shared = r.vec();
    let docs: Vec<Vec<f32>> = (0..64).map(|_| mix(&shared, &r.vec(), 0.55)).collect();
    let norm = cos(&shared, &shared) / shared.iter().map(|x| x * x).sum::<f32>().sqrt();
    let c: Vec<f32> = shared.iter().map(|x| x * norm * 0.77).collect();
    let quant = Quantizer::new(D, 1, if centred { &c } else { &[] }).unwrap();
    let codes: Vec<Parts> = docs.iter().map(|d| quant.encode(d).unwrap()).collect();
    let (corpus, cands) = (corpus(&[0; 64]), pool(64));
    let (mut sum, mut bias, mut n) = (0.0, 0.0, 0.0);
    for _ in 0..20 {
        let q = mix(&docs[3], &r.vec(), 0.6);
        let x = corpus
            .multi(&quant.query(&q).unwrap(), &codes.iter().collect::<Vec<_>>(), &cands)
            .unwrap();
        for (d, row) in docs.iter().zip(x.chunks_exact(N_MULTI)) {
            let e = row[0] - cos(&q, d);
            (sum, bias, n) = (sum + e.abs(), bias + e, n + 1.0);
        }
    }
    (sum / n, (bias / n).abs())
}

#[test]
fn the_estimate_is_close_and_a_centre_makes_it_closer() {
    let (plain, plain_bias) = error(false);
    let (centred, bias) = error(true);
    assert!(plain < 0.04 && plain_bias < 0.015, "{plain} {plain_bias}");
    assert!(centred < 0.02 && bias < 0.01, "{centred} {bias}");
    assert!(centred < plain);
}

#[test]
fn one_matching_part_among_eight_wins_where_the_mean_would_hide_it() {
    let mut r = Rnd(11);
    let q = r.vec();
    let answer = mix(&q, &r.vec(), 0.7);
    // Text 0: sieben fremde Abschnitte und die Antwort. Text 1: acht Abschnitte, alle nur ein wenig aehnlich.
    let mut a: Vec<f32> = (0..7).flat_map(|_| r.vec()).collect();
    a.extend(&answer);
    let b: Vec<f32> = (0..8).flat_map(|_| mix(&q, &r.vec(), 0.3)).collect();
    let mean = |v: &[f32]| (0..D).map(|i| v.chunks(D).map(|p| p[i]).sum()).collect::<Vec<f32>>();
    assert!(cos(&q, &mean(&a)) < cos(&q, &mean(&b)), "sonst prueft der Test nichts");
    let quant = Quantizer::new(D, 1, &[]).unwrap();
    let (a, b) = (quant.encode(&a).unwrap(), quant.encode(&b).unwrap());
    let x = corpus(&[0, 1])
        .multi(&quant.query(&q).unwrap(), &[&a, &b], &pool(2))
        .unwrap();
    assert!(x[0] > x[N_MULTI] + 0.2, "{x:?}");
    assert!(x[3] > x[N_MULTI + 3], "mv_focus: {x:?}");
    assert_eq!(a.bytes(), 8 * 56);
}

#[test]
fn neighbours_and_sessions_count_only_inside_their_session() {
    let mut r = Rnd(3);
    let (q, other) = (r.vec(), r.vec());
    let quant = Quantizer::new(D, 1, &[]).unwrap();
    let (good, bad) = (quant.encode(&q).unwrap(), quant.encode(&other).unwrap());
    // Sitzung 0: Einheiten 0, 1, 2; Sitzung 1: Einheit 3. Treffer ist Einheit 0.
    let x = corpus(&[0, 0, 0, 1])
        .multi(&quant.query(&q).unwrap(), &[&good, &bad, &bad, &bad], &pool(4))
        .unwrap();
    let row = |i: usize| &x[i * N_MULTI..(i + 1) * N_MULTI];
    assert_eq!((row(1)[6], row(1)[7]), (1.0, 1.0));
    assert_eq!((row(2)[6], row(2)[7]), (0.0, 1.0));
    assert_eq!((row(3)[6], row(3)[7]), (0.0, 0.0));
}

#[test]
fn deterministic_and_hostile_input_is_refused() {
    let mut r = Rnd(5);
    let v: Vec<f32> = (0..3).flat_map(|_| r.vec()).collect();
    let quant = Quantizer::new(D, 9, &[]).unwrap();
    assert_eq!(quant.encode(&v), Quantizer::new(D, 9, &[]).unwrap().encode(&v));
    assert_ne!(quant.encode(&v), Quantizer::new(D, 10, &[]).unwrap().encode(&v));
    assert!(Quantizer::new(0, 1, &[]).is_none());
    assert!(Quantizer::new(100, 1, &[]).is_none());
    assert!(Quantizer::new(D, 1, &[0.0; 3]).is_none());
    assert!(Quantizer::new(D, 1, &[f32::NAN; D]).is_none());
    assert!(quant.encode(&v[1..]).is_none());
    assert!(quant.encode(&[0.0; D]).is_none(), "keine Richtung");
    assert!(quant.encode(&[f32::NAN; D]).is_none());
    assert!(quant.encode(&vec![1.0; 9 * D]).is_none(), "mehr als 8 Teile");
    assert!(quant.query(&[]).is_none());
    let (q, p) = (quant.query(&v).unwrap(), quant.encode(&v).unwrap());
    let none = Parts::default();
    let c = corpus(&[0, 0]);
    assert!(c.multi(&q, &[&p], &pool(2)).is_none());
    // Ein Text ohne Teile, und ein Pool nur aus solchen: endliche Werte.
    for parts in [[&p, &none], [&none, &none]] {
        assert!(c.multi(&q, &parts, &pool(2)).unwrap().iter().all(|v| v.is_finite()));
    }
    assert!(c.multi(&q, &[], &[]).unwrap().is_empty());
}
