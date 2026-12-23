//! Haertung: feindliche Zahlen, Schrift und Groessen, 16 Threads, Trennung der Mandanten, gleiche Ausgabe je Lauf.
//!
//! Zufall kommt aus einem festen Keim, jeder Fehlschlag ist also wiederholbar.

use cortex_ben::Rng;
use cortex_ltr::*;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

/// Stuecke, aus denen Fragen und Texte entstehen: Beugung, RTL, zerlegte Zeichen, Steuerzeichen, Emoji.
const PIECES: [&str; 28] = [
    "grey",
    "cat",
    "Berlin",
    "2023",
    "Anna",
    "Straße",
    "über",
    "u\u{308}ber",
    "كتاب",
    "كِتَابٌ",
    "שלום",
    "שָׁלוֹם",
    "\u{202b}",
    "\u{200f}",
    "\u{200d}",
    "\u{301}\u{301}\u{301}",
    "東京",
    "हिन्दी",
    "ที่นี่",
    "İstanbul",
    "👩\u{200d}👩\u{200d}👧",
    "\0",
    "\u{ffff}",
    "\u{10ffff}",
    "?",
    "؟",
    ".",
    "\n",
];

fn text(r: &mut Rng, most: usize) -> String {
    let n = r.below(most + 1);
    let mut s = String::new();
    for _ in 0..n {
        s.push_str(PIECES[r.below(PIECES.len())]);
        if r.below(4) > 0 {
            s.push(' ');
        }
    }
    s
}

fn corpus(r: &mut Rng, units: usize) -> Corpus {
    let mut c = Corpus::new();
    for _ in 0..units {
        let speaker = ["Anna", "", "?!", "שלום", "u\u{308}"][r.below(5)];
        let meta = UnitMeta {
            session: r.below(4) as u32,
            user: r.below(2) == 0,
            speaker: (r.below(3) > 0).then_some(speaker),
        };
        c.push(&text(r, 30), meta);
    }
    c
}

/// Merkmale im Format von Ben v1: 32 und die fuenf Wortmerkmale.
fn row_set(c: &Corpus, q: &str, k: &[Candidate], s: &mut Scratch, fs: &mut FusionScratch) -> Vec<f32> {
    let mut x = Vec::new();
    c.features(q, k, s, &mut x);
    let f = c.fusion(q, k, fs).expect("Wortmerkmale gibt es immer");
    x.chunks(N_FEATURES)
        .zip(f.chunks(N_FUSION))
        .flat_map(|(a, b)| [a, b].concat())
        .collect()
}

fn plain(units: u32) -> Vec<Candidate> {
    (0..units)
        .map(|unit| Candidate {
            unit,
            base: 9.0 - unit as f32,
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn say(texts: &[&str]) -> Corpus {
    let mut c = Corpus::new();
    texts.iter().for_each(|t| {
        c.push(t, UnitMeta::default());
    });
    c
}

fn value(c: &Corpus, q: &str, unit: usize, name: &str) -> f32 {
    let mut x = Vec::new();
    c.features(q, &plain(c.len() as u32), &mut Scratch::default(), &mut x);
    x[unit * N_FEATURES + FEATURES.iter().position(|f| *f == name).unwrap()]
}

#[test]
fn any_text_and_any_retrieval_score_give_finite_points() {
    let odd = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::MIN,
        f32::MIN_POSITIVE,
        1e-45,
        -0.0,
        0.0,
        1.0,
    ];
    let mut r = Rng(1);
    let (mut s, mut fs, mut words, mut p) = <(Scratch, FusionScratch, Associations, Vec<f32>)>::default();
    let mut b = Brains::with_ben(OnlineParams {
        slots: 64,
        ..Default::default()
    })
    .unwrap();
    for round in 0..600 {
        let n = 1 + r.below(24);
        let c = corpus(&mut r, n);
        let q = text(&mut r, if round % 50 == 0 { 400 } else { 12 });
        let mut k: Vec<Candidate> = (0..n as u32)
            .map(|unit| Candidate {
                unit,
                base: r.unit() * 9.0,
            })
            .collect();
        k.sort_by(|a, b| b.base.total_cmp(&a.base));
        for _ in 0..r.below(4) {
            let at = r.below(n);
            k[at].base = odd[r.below(odd.len())];
        }
        let x = row_set(&c, &q, &k, &mut s, &mut fs);
        assert!(x.iter().all(|v| v.is_finite()), "{round} {q:?} {k:?}");
        let d = c.dialog(&q, &k, &Dialog::default());
        assert!(d.iter().all(|v| (0.0..=1.0).contains(v)), "{round}");
        c.associations(&q, &k, &mut words);
        let pool = Pool { x: &x, words: &words };
        if n > 1 {
            let (helped, shown) = ([r.below(n)], (0..n).collect::<Vec<_>>());
            let u = b
                .update(
                    "a",
                    &pool,
                    &Feedback {
                        helped: &helped,
                        shown: &shown,
                    },
                )
                .unwrap();
            assert!(u.confidence.is_finite() && (0.0..=1.0).contains(&u.trust), "{u:?}");
        }
        b.score("a", &pool, &mut p).unwrap();
        assert!(p.len() == n && p.iter().all(|v| v.is_finite()), "{round}");
    }
}

/// Dieselbe Schreibung fuers Auge muss dasselbe Wort sein, auch wenn die Zeichenfolge eine andere ist.
#[test]
fn equal_looking_words_match_in_every_script() {
    for (q, t) in [
        ("über", "u\u{308}ber"),
        ("Café", "CAFE\u{301}"),
        ("Ångström", "A\u{30a}ngstro\u{308}m"),
        ("Việt", "Vie\u{323}\u{302}t"),
        ("istanbul", "İSTANBUL"),
        ("ΟΔΟΣ", "οδος"),
        ("كتاب", "كِتَابٌ"),
        ("كتاب", "كتـــاب"),
        ("كتاب", "\u{202b}كتاب\u{202c}"),
        ("שלום", "שָׁלוֹם"),
        ("שלום", "\u{200f}שלום\u{200f}"),
        ("Donaudampf", "Donau\u{ad}dampf"),
    ] {
        for (a, b) in [(q, t), (t, q)] {
            let c = say(&[b, "etwas anderes"]);
            assert_eq!(value(&c, a, 0, "cov_plain"), 1.0, "{a:?} gegen {b:?}");
            assert_eq!(value(&c, a, 0, "query_len"), 1.0, "{a:?} ist ein Wort");
            assert_eq!(value(&c, a, 0, "unseen_frac"), 0.0, "{a:?} gegen {b:?}");
        }
    }
    // Vokalzeichen und Tonzeichen trennen kein Wort.
    for w in ["हिन्दी", "ที่นี่", "বাংলা"] {
        assert_eq!(value(&say(&[w]), w, 0, "query_len"), 1.0, "{w}");
    }
    // Verschiedene Woerter bleiben verschieden; lose Zeichen ergeben keines.
    assert_eq!(value(&say(&["schon"]), "schön", 0, "cov_plain"), 0.0);
    assert_eq!(value(&say(&["x"]), "\u{301}\u{200f} \u{308}", 0, "query_len"), 0.0);
}

#[test]
fn questions_end_with_the_mark_of_their_script() {
    let c = say(&["أين القطة؟", "猫はどこ？", "where is it?\u{200f} ", "it is here."]);
    let got: Vec<f32> = (0..4).map(|i| value(&c, "x", i, "doc_is_question")).collect();
    assert_eq!(got, [1.0, 1.0, 1.0, 0.0]);
}

/// Der Aufwand waechst mit der Laenge, nicht mit ihrem Quadrat.
#[test]
fn huge_queries_and_texts_stay_cheap() {
    let big: String = (0..300_000).map(|i| format!("w{i} ")).collect();
    let echo = "grey cat ".repeat(300_000);
    let c = say(&["grey cat", &big, &echo]);
    let k = plain(3);
    let t = Instant::now();
    let mut words = Associations::default();
    c.associations(&big, &k, &mut words);
    let mut fs = FusionScratch::default();
    let q = format!("{} grey cat", (0..40).map(|i| format!("w{i} ")).collect::<String>());
    for q in [&big, &q] {
        let x = row_set(&c, q, &k, &mut Scratch::default(), &mut fs);
        assert!(x.iter().all(|v| v.is_finite()));
    }
    assert!(t.elapsed() < Duration::from_secs(10), "{:?}", t.elapsed());
}

/// Ein Absturz mitten in der Rechnung fuer Mandant A darf im Puffer nichts hinterlassen, was B sieht.
#[test]
fn a_panic_leaves_nothing_of_one_tenant_in_the_scratch_of_the_next() {
    let (a, b) = (say(&["grey cat", "cat"]), say(&["fine weather", "rain today"]));
    let mut s = Scratch::default();
    let mut x = Vec::new();
    let bad = [Candidate { unit: 0, base: 2.0 }, Candidate { unit: 77, base: 1.0 }];
    assert!(catch_unwind(AssertUnwindSafe(|| a.features("grey cat", &bad, &mut s, &mut x))).is_err());
    let (mut got, mut want) = (Vec::new(), Vec::new());
    b.features("snow", &plain(2), &mut s, &mut got);
    b.features("snow", &plain(2), &mut Scratch::default(), &mut want);
    assert_eq!(bits(&got), bits(&want));
}

struct Case {
    x: Vec<f32>,
    words: Associations,
}

impl Case {
    fn new(r: &mut Rng) -> Self {
        let c = corpus(r, 8);
        let (q, k) = (text(r, 10), plain(8));
        let x = row_set(&c, &q, &k, &mut Scratch::default(), &mut FusionScratch::default());
        let mut words = Associations::default();
        c.associations(&q, &k, &mut words);
        Self { x, words }
    }

    fn pool(&self) -> Pool<'_> {
        Pool {
            x: &self.x,
            words: &self.words,
        }
    }
}

const ALL: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

fn teach(b: &mut Brains, who: &str, c: &Case, helped: &[usize]) -> Result<Update, OnlineError> {
    b.update(who, &c.pool(), &Feedback { helped, shown: &ALL })
}

fn small(p: OnlineParams) -> OnlineParams {
    OnlineParams { slots: 64, ..p }
}

/// `(m, P, J)` aus der Textform.
fn state(b: &Brains, who: &str) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let s = b.export(who).unwrap();
    let n = ben().n_features() + 1;
    let v: Vec<f64> = (s.lines().skip(1))
        .map(|l| match l.len() {
            16 => f64::from_bits(u64::from_str_radix(l, 16).unwrap()),
            _ => f64::from(f32::from_bits(u32::from_str_radix(l, 16).unwrap())),
        })
        .collect();
    (v[..n].to_vec(), v[n..n + n * n].to_vec(), v[n + n * n..].to_vec())
}

fn length(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Was `Brains::new` annimmt, bleibt auch an den Raendern endlich und in den zugesagten Grenzen.
#[test]
fn accepted_settings_never_break_the_bounds() {
    let mut r = Rng(2);
    let cases: Vec<Case> = (0..6).map(|_| Case::new(&mut r)).collect();
    let sizes = [1e-300, 1e-6, 0.2, 3.0, 1e3, 1e6, 1e30, 1e200, f64::MAX];
    let mut accepted = 0;
    for _ in 0..400 {
        let mut one = || sizes[r.below(sizes.len())];
        let (tau, weight, max_shift, rate) = (one(), one(), one(), one() as f32);
        let p = small(OnlineParams {
            tau,
            weight,
            max_shift,
            word_rate: rate,
            drift: [0.0, 0.01, 0.9][r.below(3)],
            guard: [Guard::default(), Guard::OFF][r.below(2)],
            ..Default::default()
        });
        let Ok(mut b) = Brains::with_ben(p) else { continue };
        accepted += 1;
        for i in 0..60 {
            let c = &cases[r.below(cases.len())];
            let u = teach(&mut b, "a", c, &[r.below(8)]).unwrap();
            assert!((0.0..=1.000001).contains(&u.confidence), "{p:?} {i} {u:?}");
        }
        let (m, cov, j) = state(&b, "a");
        assert!(cov.iter().all(|v| v.is_finite()), "{p:?}");
        assert!(length(&m) <= max_shift * 1.000001, "{p:?} {}", length(&m));
        assert!(length(&j) <= max_shift * 1.0001, "{p:?} {}", length(&j));
        let mut out = Vec::new();
        for c in &cases {
            b.score("a", &c.pool(), &mut out).unwrap();
            assert!(out.iter().all(|v| v.is_finite()), "{p:?} {out:?}");
        }
    }
    assert!(accepted > 20, "{accepted}");
}

/// Ohne Namen teilten sich alle Aufrufer, die ihn vergessen, ein Brain.
#[test]
fn a_brain_needs_a_name_of_bounded_length() {
    let c = Case::new(&mut Rng(3));
    let mut b = Brains::with_ben(small(OnlineParams::default())).unwrap();
    teach(&mut b, "a", &c, &[1]).unwrap();
    let long = "x".repeat(300);
    for who in ["", &long] {
        assert!(matches!(teach(&mut b, who, &c, &[1]), Err(OnlineError::Invalid(_))));
    }
    assert_eq!(b.len(), 1);
}

/// Wer denselben Treffer mehrfach meldet, bekommt dasselbe wie bei einer Meldung und verdraengt keinen anderen.
#[test]
fn repeated_places_in_a_feedback_count_once() {
    let c = Case::new(&mut Rng(4));
    let p = small(OnlineParams::default());
    let run = |helped: &[usize], shown: &[usize]| {
        let mut b = Brains::with_ben(p).unwrap();
        let u = b.update("a", &c.pool(), &Feedback { helped, shown }).unwrap();
        (u.pairs, b.export("a").unwrap())
    };
    let mut many = vec![3; 40];
    many.push(5);
    assert!(run(&[3, 5], &[0, 1]) == run(&many, &[0, 0, 0, 1, 1]));
}

/// Eine geladene Datei darf die Grenzen nicht umgehen, die beim Lernen gelten.
#[test]
fn an_imported_state_keeps_the_limits() {
    let c = Case::new(&mut Rng(5));
    let p = small(OnlineParams::default());
    let mut b = Brains::with_ben(p).unwrap();
    for i in 0..10 {
        teach(&mut b, "a", &c, &[i % 8]).unwrap();
    }
    let good = b.export("a").unwrap();
    let n = ben().n_features() + 1;
    let with = |at: std::ops::Range<usize>, v: String| {
        let mut l: Vec<String> = good.lines().map(String::from).collect();
        l[1 + at.start..1 + at.end].fill(v);
        l.join("\n")
    };
    let wide = |v: f64| format!("{:016x}", v.to_bits());
    let cells = n + n * n..n + n * n + p.slots;
    for (what, bad) in [
        ("m", with(0..n, wide(1e300))),
        ("m", with(0..n, wide(100.0))),
        ("J", with(cells.clone(), format!("{:08x}", f32::MAX.to_bits()))),
        ("J", with(cells, format!("{:08x}", 50f32.to_bits()))),
        ("P negativ", with(n..n + 1, wide(-1.0))),
        ("P riesig", with(n..n + n * n, wide(1e300))),
        ("P unmoeglich", with(n + 1..n + 2, wide(5.0))),
    ] {
        let mut f = Brains::with_ben(p).unwrap();
        assert!(f.import("a", &bad).is_err(), "{what}");
        assert!(f.is_empty(), "{what}");
    }
    let mut f = Brains::with_ben(p).unwrap();
    f.import("a", &good).unwrap();
    assert_eq!(f.export("a").unwrap(), good);
}

#[test]
fn weights_that_overflow_are_refused_at_load() {
    let huge = format!("{:08x}", f32::MAX.to_bits());
    let bil = |w: &str| format!("cortex-ltr-bilinear 1 2 0\n00000000\n00000000\n3f800000\n3f800000\n{w}\n{w}");
    assert!(Bilinear::from_text(&bil(&huge)).is_err());
    assert!(Bilinear::from_text(&bil("3f800000")).is_ok());
    // Rang 1, a riesig, b = 0: unendlich mal null waere NaN und kaeme an jedem Vergleich vorbei.
    let ab = format!("cortex-ltr-bilinear 1 1 1\n00000000\n3f800000\n00000000\n{huge}\n00000000");
    assert!(Bilinear::from_text(&ab).is_err());
    let gbdt = |w: &str| format!("cortex-ltr 1 1 2\n0 1 {w}\n0 1 {w}");
    assert!(Model::from_text(&gbdt(&huge)).is_err());
    assert!(Model::from_text(&gbdt("3f800000")).is_ok());
}

/// Eine kaputte Zelle im Trainingssatz darf kein Modell ergeben, das sich nicht mehr laden laesst.
#[test]
fn training_survives_broken_cells() {
    let mut r = Rng(6);
    let odd = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    let (mut x, mut gain, groups) = (Vec::new(), Vec::new(), (1..=50).map(|g| g * 8).collect::<Vec<usize>>());
    for i in 0..400 {
        let hit = r.unit();
        x.extend([
            if i % 5 == 0 { odd[i / 5 % 3] } else { hit },
            hit,
            if i % 2 == 0 { f32::NAN } else { r.unit() },
        ]);
        gain.push((hit > 0.8) as u8 as f32);
    }
    let set = TrainSet {
        x: &x,
        n_features: 3,
        gain: &gain,
        groups: &groups,
        weight: &[1.0; 50],
    };
    let long = BilinearParams {
        epochs: 60,
        ..Default::default()
    };
    let m = train_bilinear(&set, &long);
    let back = Bilinear::from_text(&m.to_text()).expect("ladbar");
    let mut s = Vec::new();
    back.score(&x, &mut s);
    assert!(s.iter().all(|v| v.is_finite()));
    // Merkmal 1 ist heil und entscheidet: das Modell muss es trotz der Nachbarn gelernt haben.
    let ok = |s: &[f32]| {
        let top = |c: &[f32]| (0..8).max_by(|&a, &b| c[a].total_cmp(&c[b])).unwrap();
        let pools = s.chunks(8).zip(gain.chunks(8)).filter(|(_, g)| g.contains(&1.0));
        let (hit, all) = pools.fold((0, 0), |(h, n), (s, g)| (h + (g[top(s)] == 1.0) as usize, n + 1));
        hit as f64 / all as f64
    };
    assert!(ok(&s) > 0.9, "{}", ok(&s));
    let p = TrainParams {
        trees: 30,
        leaves: 6,
        min_leaf: 5,
        ..Default::default()
    };
    let m = train(&set, &p);
    let back = Model::from_text(&m.to_text()).expect("ladbar");
    assert_eq!(back, m);
    back.score(&x, &mut s);
    assert!(ok(&s) > 0.9, "{}", ok(&s));
}

/// NaN liegt beim Lernen auf derselben Seite wie beim Bewerten.
#[test]
fn a_missing_value_means_the_same_in_training_and_scoring() {
    let (mut x, mut gain) = (Vec::new(), Vec::new());
    for i in 0..400 {
        x.push(if i % 4 == 0 { f32::NAN } else { (i % 7) as f32 });
        gain.push((i % 4 == 0) as u8 as f32);
    }
    let groups: Vec<usize> = (1..=50).map(|g| g * 8).collect();
    let set = TrainSet {
        x: &x,
        n_features: 1,
        gain: &gain,
        groups: &groups,
        weight: &[1.0; 50],
    };
    let p = TrainParams {
        trees: 20,
        leaves: 4,
        min_leaf: 5,
        ..Default::default()
    };
    let mut s = Vec::new();
    train(&set, &p).score(&[f32::NAN, 0.0, 3.0, 6.0], &mut s);
    assert!(s[1..].iter().all(|v| s[0] > *v), "{s:?}");
}

#[test]
fn calibrated_values_stay_probabilities_for_any_pool() {
    let score: Vec<f32> = (0..80).map(|i| (i * 13 % 17) as f32 / 4.0).collect();
    let relevant: Vec<bool> = score.iter().map(|s| *s > 2.0).collect();
    let groups: Vec<usize> = (1..=10).map(|g| g * 8).collect();
    let set = CalSet {
        score: &score,
        relevant: &relevant,
        groups: &groups,
        weight: &[1.0; 10],
    };
    let mut out = Vec::new();
    for method in [Method::Platt, Method::Isotonic] {
        for input in [Input::Raw, Input::Pool] {
            let c = Calibrator::fit(&set, method, input).unwrap();
            for pool in [
                &[-3e6f32, -2e6][..],
                &[f32::MIN, f32::MIN],
                &[f32::MAX, f32::MIN, 0.0],
                &[f32::NAN, f32::INFINITY],
                &[],
            ] {
                c.calibrate(pool, &mut out);
                assert!(out.iter().all(|p| (0.0..=1.0).contains(p)), "{pool:?} {out:?}");
            }
            // Verschieben aendert im Pool nichts, auch weit unter null nicht.
            if input == Input::Pool {
                let (mut near, mut far) = (Vec::new(), Vec::new());
                c.calibrate(&[0.0, 1024.0], &mut near);
                c.calibrate(&[-4194304.0, -4193280.0], &mut far);
                assert_eq!(near, far);
            }
        }
    }
    // Ein flacher Kalibrator rechnet 0 mal unendlich.
    let flat = Calibrator::from_text(&format!("cortex-ltr-calibrator 1 platt pool 2\n{:016x}\n{:016x}", 0, 0)).unwrap();
    flat.calibrate(&[-3e6, -2e6], &mut out);
    assert_eq!(out, [0.5, 0.5]);
}

#[test]
fn selection_survives_broken_items() {
    let it = |rel, mask| Item {
        rel,
        cost: 1,
        mask,
        session: 0,
    };
    let p = CoverParams {
        alpha: 1.0,
        beta: 1.0,
        gamma: 1.0,
    };
    // Mehr Gewichte, als eine Maske Bits hat.
    assert_eq!(select(&[it(0.0, 1 << 63)], &[1.0; 70], 9, p), [0]);
    let items = [
        it(f32::NAN, 0),
        it(f32::NEG_INFINITY, 0),
        it(-1.0, 0),
        it(0.5, 1),
        it(0.2, 2),
    ];
    assert_eq!(select(&items, &[1.0, f32::NAN, 1.0], 2, p), [3, 4]);
}

/// Neue Tabellen haben je Lauf einen anderen Zufallskeim: die Ausgabe darf davon nichts merken.
#[test]
fn runs_are_bit_identical() {
    let run = || {
        let mut r = Rng(7);
        let mut b = Brains::with_ben(small(OnlineParams::default())).unwrap();
        let (mut log, mut out) = (Vec::new(), Vec::new());
        for i in 0..80 {
            let c = Case::new(&mut r);
            teach(&mut b, ["a", "b", "c"][i % 3], &c, &[r.below(8)]).unwrap();
            b.score(["a", "b", "c"][i % 3], &c.pool(), &mut out).unwrap();
            log.extend(bits(&c.x));
            log.extend(bits(&out));
        }
        (log, b.export("a"), b.export("b"))
    };
    let first = run();
    for _ in 0..4 {
        assert!(run() == first);
    }
}

/// 16 Threads, jeder ein Mandant, alle auf denselben Brains, demselben Korpus und demselben Zwischenspeicher.
#[test]
fn sixteen_threads_get_what_one_thread_gets() {
    const THREADS: usize = 16;
    let mut r = Rng(8);
    let shared = corpus(&mut r, 24);
    let questions: Vec<String> = (0..20).map(|_| text(&mut r, 10)).collect();
    let k = plain(24);
    let ask = |b: &RwLock<Brains>, t: usize| -> (Vec<u32>, String) {
        let (mut s, mut fs, mut words, mut out) = <(Scratch, FusionScratch, Associations, Vec<f32>)>::default();
        let (who, mut log) = (format!("brain-{t}"), Vec::new());
        for i in 0..60 {
            let q = &questions[(i * (t + 1)) % questions.len()];
            let x = row_set(&shared, q, &k, &mut s, &mut fs);
            shared.associations(q, &k, &mut words);
            let pool = Pool { x: &x, words: &words };
            let fb = Feedback {
                helped: &[(i * 5 + t) % 24],
                shown: &ALL,
            };
            if !ALL.contains(&fb.helped[0]) || i % 2 == 0 {
                b.write().unwrap().update(&who, &pool, &fb).unwrap();
            }
            b.read().unwrap().score(&who, &pool, &mut out).unwrap();
            log.extend(bits(&out));
        }
        let state = b.read().unwrap().export(&who).unwrap();
        (log, state)
    };
    let new = || RwLock::new(Brains::with_ben(small(OnlineParams::default())).unwrap());
    let alone: Vec<_> = (0..THREADS).map(|t| ask(&new(), t)).collect();
    let (b, cache) = (new(), Mutex::new(QueryCache::new(4, 8, THREADS).unwrap()));
    let start = std::sync::Barrier::new(THREADS);
    let together: Vec<_> = std::thread::scope(|sc| {
        let h: Vec<_> = (0..THREADS)
            .map(|t| {
                let (b, cache, start, ask, questions) = (&b, &cache, &start, &ask, &questions);
                sc.spawn(move || {
                    start.wait();
                    for (i, q) in questions.iter().cycle().take(400).enumerate() {
                        // Gleiche Fragen, je Mandant ein anderer Vektor: ein fremder Treffer faellt sofort auf.
                        let v = cache
                            .lock()
                            .unwrap()
                            .get_or_embed(&format!("t{t}"), q, |_| Some(vec![t as f32; 4]));
                        assert_eq!(v.unwrap()[..], [t as f32; 4], "{i}");
                    }
                    ask(b, t)
                })
            })
            .collect();
        h.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(alone == together);
    assert_eq!(cache.lock().unwrap().tenants(), THREADS);
    assert!((0..THREADS).all(|t| cache.lock().unwrap().len(&format!("t{t}")) <= 8));
    assert_eq!(Arc::as_ptr(&ben()), Arc::as_ptr(&ben()));
}
