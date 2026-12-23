//! Widerlegungstests: Jedes Modul bekommt einen Fall, den es gewinnt und die Vergleichsverfahren
//! nachweislich nicht können, und einen, in dem es nichts bringt oder schadet.
//!
//! Die Fälle sind **konstruiert**. Sie zeigen, was die Mathematik trennen kann, nicht wie oft
//! das in echten Texten vorkommt. Das misst `examples/realdata.rs`.

use cortex_ben::bradley_terry::{Comparisons, Options};
use cortex_ben::cone::ConeBank;
use cortex_ben::levy::{role_product, Similarity};
use cortex_ben::path::{Edge, Interval, TypedGraph};
use cortex_ben::pursuit::Evidence;
use cortex_ben::wasserstein::{Scratch, Slices};
use cortex_ben::{dot, normalize, Rng};

fn near(r: &mut Rng, u: &[f32], s: f32) -> Vec<f32> {
    let mut v: Vec<f32> = u.iter().map(|x| x + s * r.gauss()).collect();
    normalize(&mut v);
    v
}

fn mean(t: &[f32], d: usize) -> Vec<f32> {
    let n = (t.len() / d) as f32;
    (0..d).map(|k| t.iter().skip(k).step_by(d).sum::<f32>() / n).collect()
}

fn maxsim(q: &[f32], t: &[f32], d: usize) -> f32 {
    let mut s = Similarity::default();
    s.fill(q, t, d).unwrap();
    let v: Vec<f32> = s.row_max().collect();
    v.iter().sum::<f32>() / v.len() as f32
}

fn order(q: &[f32], t: &[f32], d: usize) -> f32 {
    let mut s = Similarity::default();
    s.fill(q, t, d).unwrap();
    s.sharpen(0.5);
    s.order(0, t.len() / d).ratio()
}

// ---- Modul 1: Kegel ----

#[test]
fn kegel_gewinnt_bei_gelernter_hierarchie() {
    // Kind und Elternteil liegen in derselben Richtung wie die Frage, gleich weit entfernt.
    let mut r = Rng(1);
    let (mut cone_ok, n) = (0, 300);
    for _ in 0..n {
        let q = r.direction(32);
        let v = near(&mut r, &q, 0.01);
        let mut b = ConeBank::new(32, 0.1).unwrap();
        b.push(&v, 3.0).unwrap(); // spezieller
        b.push(&v, 1.0).unwrap(); // allgemeiner
        let mut out = Vec::new();
        b.score(&q, 2.0, &mut out).unwrap();
        cone_ok += usize::from(out[0].energy < out[1].energy);
    }
    // Der Kosinus sieht zweimal denselben Vektor: Zufall, 50 %.
    assert_eq!(cone_ok, n);
}

#[test]
fn kegel_verworfen_wenn_radien_nichts_bedeuten() {
    // Gleicher Radius: exakt die Kosinus-Reihenfolge, null Zusatzinformation.
    let mut r = Rng(2);
    let q = r.direction(32);
    let mut b = ConeBank::new(32, 0.1).unwrap();
    let docs: Vec<Vec<f32>> = (0..200).map(|_| near(&mut r, &q, 0.3)).collect();
    docs.iter().for_each(|v| b.push(v, 2.0).unwrap());
    let mut out = Vec::new();
    b.score(&q, 2.0, &mut out).unwrap();
    for i in 0..200 {
        for j in 0..200 {
            let (ci, cj) = (dot(&q, &docs[i]), dot(&q, &docs[j]));
            if ci > cj + 1e-4 {
                assert!(out[i].cos_theta > out[j].cos_theta);
            }
        }
    }
    // Zufallsradien sind schlimmer als keine: sie zerstoeren die Kosinus-Reihenfolge.
    let mut noisy = ConeBank::new(32, 0.1).unwrap();
    docs.iter().for_each(|v| noisy.push(v, 1.0 + 2.0 * r.unit()).unwrap());
    noisy.score(&q, 2.0, &mut out).unwrap();
    let flips = (0..200)
        .flat_map(|i| (0..200).map(move |j| (i, j)))
        .filter(|&(i, j)| dot(&q, &docs[i]) > dot(&q, &docs[j]) && out[i].cos_theta < out[j].cos_theta)
        .count();
    assert!(flips > 1_990, "nur {flips} von 19900 Paaren verdreht");
}

// ---- Modul 2: Pfade ----

const AFFECTS: u8 = 0;
const FIXES: u8 = 1;

fn edge(from: u32, to: u32, rel: u8, weight: f32, a: i64, b: i64) -> Edge {
    Edge {
        from,
        to,
        rel,
        weight,
        valid: Interval::new(a, b),
    }
}

#[test]
fn pfad_gewinnt_wo_die_staerkere_kette_zeitlich_reisst() {
    // 0 Frage, 1/2 Zwischenschritte, 3 Koeder, 4 richtige Antwort.
    let edges = vec![
        edge(0, 1, AFFECTS, -0.1, 0, 10),
        edge(1, 3, FIXES, -0.1, 20, 30), // staerker, aber nie gleichzeitig gueltig
        edge(0, 2, AFFECTS, -0.5, 0, 10),
        edge(2, 4, FIXES, -0.5, 5, 15),
    ];
    let pattern = [1 << AFFECTS, 1 << FIXES];
    let run = |e: Vec<Edge>| {
        let g = TypedGraph::new(5, e).unwrap();
        g.search(&[(0, 0.0)], &pattern, Interval::ALWAYS, 8).unwrap().hits
    };
    assert_eq!(run(edges.clone()).iter().map(|h| h.node).collect::<Vec<_>>(), [4]);
    // Ablation: ohne Zeit gewinnt der Koeder.
    let timeless = edges
        .into_iter()
        .map(|e| Edge {
            valid: Interval::ALWAYS,
            ..e
        })
        .collect();
    assert_eq!(run(timeless)[0].node, 3);
}

#[test]
fn naives_max_plus_ist_mit_zeitschnitt_falsch() {
    // Zwei Wege zu Knoten 1; nur der schwaechere gilt noch, wenn 1 → 2 beginnt.
    let g = TypedGraph::new(
        3,
        vec![
            edge(0, 1, 0, -0.1, 0, 5),
            edge(0, 1, 0, -0.9, 0, 20),
            edge(1, 2, 0, -0.1, 10, 20),
        ],
    )
    .unwrap();
    // Ein Etikett je Knoten ist genau der Bellman-Schritt des Halbrings.
    let naive = g.search(&[(0, 0.0)], &[1, 1], Interval::ALWAYS, 1).unwrap();
    assert!(naive.hits.is_empty() && !naive.exact);
    let exact = g.search(&[(0, 0.0)], &[1, 1], Interval::ALWAYS, 8).unwrap();
    assert_eq!((exact.hits[0].node, exact.hits[0].score), (2, -1.0));
}

#[test]
fn pfad_verworfen_bei_direktem_beleg() {
    // Ein Schritt ohne Zeitkonflikt: dieselbe Reihenfolge wie Sortieren nach Kantengewicht.
    let mut r = Rng(3);
    let w: Vec<f32> = (0..50).map(|_| -r.unit()).collect();
    let edges = w
        .iter()
        .enumerate()
        .map(|(i, w)| edge(0, i as u32 + 1, 0, *w, 0, 1))
        .collect();
    let g = TypedGraph::new(51, edges).unwrap();
    let got: Vec<usize> = g
        .search(&[(0, 0.0)], &[1], Interval::ALWAYS, 4)
        .unwrap()
        .hits
        .iter()
        .map(|h| h.node as usize - 1)
        .collect();
    let mut want: Vec<usize> = (0..50).collect();
    want.sort_by(|a, b| w[*b].total_cmp(&w[*a]));
    assert_eq!(got, want);
}

// ---- Modul 3: Sliced Wasserstein ----

fn sw(s: &Slices, q: &[f32], t: &[f32]) -> f32 {
    s.local(
        &s.query(q).unwrap(),
        &s.document(t).unwrap(),
        1,
        &mut Scratch::default(),
    )
    .distance
}

#[test]
fn wasserstein_gewinnt_bei_gleichem_mittel_und_anderer_verteilung() {
    let (d, mut r) = (32, Rng(4));
    let s = Slices::new(d, 32, 1).unwrap();
    for _ in 0..200 {
        let (a, b) = (r.direction(d), r.direction(d));
        let mid: Vec<f32> = a.iter().zip(&b).map(|(x, y)| 0.5 * (x + y)).collect();
        let q = [&a[..], &b, &a, &b].concat(); // zwei Bedeutungen
        let blur = [&mid[..], &mid, &mid, &mid].concat(); // Durchschnittsbrei
        let same = [&b[..], &a, &b, &a].concat();
        let (mq, mb) = (mean(&q, d), mean(&blur, d));
        assert!(
            mq.iter().zip(&mb).all(|(x, y)| (x - y).abs() < 1e-6),
            "Mittelwert muss gleich sein"
        );
        assert!(sw(&s, &q, &same) < 1e-6 && sw(&s, &q, &blur) > 0.03);
    }
}

#[test]
fn wasserstein_verworfen_bei_vertauschten_rollen_und_teildeckung() {
    let (d, mut r) = (32, Rng(5));
    let s = Slices::new(d, 32, 1).unwrap();
    let mut maxsim_wins = 0;
    for _ in 0..200 {
        let t: Vec<Vec<f32>> = (0..12).map(|_| r.direction(d)).collect();
        let cat = |ix: &[usize]| ix.iter().flat_map(|i| t[*i].clone()).collect::<Vec<f32>>();
        // Rollen vertauscht: exakt blind.
        assert!(sw(&s, &cat(&[0, 1, 2]), &cat(&[2, 1, 0])) < 1e-6);
        // Alle Fragetoken da, aber durch Fuelltoken getrennt; der Koeder wiederholt eines davon.
        let q = cat(&[0, 1, 2]);
        let spread = cat(&[0, 3, 4, 5, 1, 6, 7, 8, 2]);
        let decoy = cat(&[9, 10, 0, 0, 1, 11]);
        let ms = maxsim(&q, &spread, d) > maxsim(&q, &decoy, d);
        maxsim_wins += usize::from(ms && sw(&s, &q, &spread) > sw(&s, &q, &decoy));
    }
    assert!(maxsim_wins > 150, "MaxSim schlaegt SW nur {maxsim_wins} von 200 Mal");
}

// ---- Modul 4: Lévy-Kern und Belegauswahl ----

#[test]
fn levy_gewinnt_bei_vertauschten_rollen() {
    let (d, mut r) = (64, Rng(6));
    let s = Slices::new(d, 32, 1).unwrap();
    for _ in 0..200 {
        let v: Vec<Vec<f32>> = (0..5).map(|_| r.direction(d)).collect();
        let cat = |ix: &[usize]| ix.iter().flat_map(|i| v[*i].clone()).collect::<Vec<f32>>();
        // "A repariert B" / Fuellwort davor / "B repariert A"
        let (q, same, swapped) = (cat(&[0, 1, 2]), cat(&[3, 0, 1, 2, 4]), cat(&[3, 2, 1, 0, 4]));
        assert!((maxsim(&q, &same, d) - maxsim(&q, &swapped, d)).abs() < 1e-6);
        assert!((sw(&s, &q, &same) - sw(&s, &q, &swapped)).abs() < 1e-6);
        assert!(order(&q, &same, d) > 0.99 && order(&q, &swapped, d) < -0.99);
    }
}

#[test]
fn rollenprodukt_legt_vertauschtes_unter_unbeteiligtes() {
    // Das einfache Tensorprodukt (a·c)(b·d) stellt die falsche Aussage UEBER fremde Texte,
    // sobald sich die Entitaeten aehneln. Das Vorzeichen des aeusseren Produkts tut das nicht.
    let (d, mut r) = (64, Rng(7));
    for _ in 0..200 {
        let common = r.direction(d);
        let (a, b) = (near(&mut r, &common, 0.1), near(&mut r, &common, 0.1));
        let (x, y) = (r.direction(d), r.direction(d));
        let tensor = |c: &[f32], e: &[f32]| dot(&a, c) * dot(&b, e);
        assert!(tensor(&b, &a) > tensor(&x, &y));
        assert!(role_product((&a, &b), (&b, &a)) < role_product((&a, &b), (&x, &y)));
    }
}

#[test]
fn levy_verworfen_bei_passiv_und_stichwortfragen() {
    let (d, mut r) = (64, Rng(8));
    let v: Vec<Vec<f32>> = (0..5).map(|_| r.direction(d)).collect();
    let cat = |ix: &[usize]| ix.iter().flat_map(|i| v[*i].clone()).collect::<Vec<f32>>();
    // "A repariert B" gegen "B wurde von A repariert": gleicher Sinn, trotzdem negativ.
    // Deshalb darf der Kern nie allein entscheiden, nur mit gelerntem Gewicht.
    assert!(order(&cat(&[0, 1, 2]), &cat(&[2, 3, 4, 0, 1]), d) < 0.0);
    // Ein einzelnes passendes Token traegt keine Reihenfolge: genau 0, keine Meinung.
    assert_eq!(order(&cat(&[0]), &cat(&[3, 0, 4]), d), 0.0);
    assert_eq!(order(&cat(&[0, 1]), &cat(&[3, 4]), d), 0.0);
}

#[test]
fn auswahl_gewinnt_gegen_kopien() {
    // Kandidaten 0..5: fuenf Kopien des Belegs fuer Facette 0. Kandidat 5 belegt Facette 1.
    let support = [0.9f32, 0.0]
        .repeat(5)
        .into_iter()
        .chain([0.0, 0.6])
        .collect::<Vec<_>>();
    let score = |i: usize| support[2 * i] + support[2 * i + 1];
    let mut pointwise: Vec<usize> = (0..6).collect();
    pointwise.sort_by(|a, b| score(*b).total_cmp(&score(*a)));
    assert!(
        !pointwise[..5].contains(&5),
        "punktweise steht der zweite Beleg ganz hinten"
    );
    let e = |origins: &'static [u32]| Evidence {
        support: &support,
        weights: &[1.0, 1.0],
        origins,
        prior: &[0.0; 6],
    };
    let s = e(&[7, 7, 7, 7, 7, 9]).select(3).unwrap();
    assert_eq!(s.picks[..2], [0, 5]);
    assert_eq!(s.gains[2], 0.0, "die Kopie darf nichts bringen");
    // Ablation: ohne Herkunft gelten Kopien als unabhaengige Bestaetigung.
    assert!(e(&[1, 2, 3, 4, 5, 6]).select(3).unwrap().gains[2] > 0.05);
}

#[test]
fn auswahl_verworfen_wenn_ein_treffer_genuegt() {
    // Eine Facette, alle aus einer Quelle: Platz 1 ist immer der punktweise beste.
    let mut r = Rng(9);
    for _ in 0..100 {
        let support: Vec<f32> = (0..20).map(|_| r.unit()).collect();
        let (origins, prior) = ([0u32; 20], [0f32; 20]);
        let s = Evidence {
            support: &support,
            weights: &[1.0],
            origins: &origins,
            prior: &prior,
        }
        .select(1)
        .unwrap();
        assert!(support.iter().all(|x| *x <= support[s.picks[0]]));
    }
}

// ---- Kalibrator ----

#[test]
fn kalibrator_verwirft_rauschen_und_scheitert_an_wechselwirkung() {
    let mut r = Rng(10);
    let (mut noise, mut xor, mut test) = (Comparisons::new(2), Comparisons::new(2), Vec::new());
    for i in 0..4000 {
        let (g, l): (f32, f32) = (r.gauss() + 1.0, r.gauss());
        // Merkmal 1 ist verkehrt herum: mit w ≥ 0 muss es exakt 0 werden.
        noise.beats(&[g, r.gauss() - 0.2], &[l, r.gauss()]).unwrap();
        // XOR: gut ist, wer gleiche Vorzeichen hat. Linear ist das nicht zu trennen.
        let sign = |r: &mut Rng| if r.below(2) == 0 { 1.0f32 } else { -1.0 };
        let (s, t) = (sign(&mut r), sign(&mut r));
        let pair = ([s, s], [t, -t]);
        if i < 3000 {
            xor.beats(&pair.0, &pair.1).unwrap();
        } else {
            test.push(pair);
        }
    }
    let fit = noise.fit(Options::default()).unwrap();
    assert!(fit.weights()[0] > 0.5 && fit.weights()[1] == 0.0, "{:?}", fit.weights());
    let free = Options {
        nonnegative: false,
        ..Options::default()
    };
    let fit = xor.fit(free).unwrap();
    let hits = test.iter().filter(|(a, b)| fit.score(a) > fit.score(b)).count() as f64 / test.len() as f64;
    assert!(hits < 0.65, "ein lineares Modell duerfte XOR nicht loesen: {hits}");
}
