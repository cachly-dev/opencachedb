//! Gespraechssignale: Sitzungsabstand, Sprecher, Eigennamen. Alles, was schon da war, bleibt, wie es war.

use cortex_ltr::fusion::{Dialog, DIALOG, N_DIALOG};
use cortex_ltr::*;
use std::time::Instant;

fn at(n: &str) -> usize {
    DIALOG.iter().position(|f| *f == n).unwrap()
}

/// (Text, Sitzung, Sprecher)
type Turn = (&'static str, u32, Option<&'static str>);

fn world(turns: &[Turn]) -> Corpus {
    let mut c = Corpus::new();
    for &(text, session, speaker) in turns {
        c.push(
            text,
            UnitMeta {
                session,
                speaker,
                ..Default::default()
            },
        );
    }
    c
}

fn pool(n: usize) -> Vec<Candidate> {
    (0..n)
        .map(|i| Candidate {
            unit: i as u32,
            base: (n - i) as f32,
        })
        .collect()
}

fn col(v: &[f32], name: &str) -> Vec<f32> {
    v.chunks(N_DIALOG).map(|r| r[at(name)]).collect()
}

const CHAT: [Turn; 6] = [
    ("I painted a sunrise over the lake last summer", 1, Some("Melanie")),
    ("That sounds lovely, did you sell it", 1, Some("Caroline")),
    ("We visited Paris in the spring", 3, Some("Caroline")),
    ("Melanie loved the museum there", 3, Some("Caroline")),
    ("The lake house needs a new roof", 6, Some("Melanie")),
    ("Nothing special happened today", 9, None),
];

#[test]
fn session_decay_falls_with_the_distance_to_the_question() {
    let c = world(&CHAT);
    let cands = pool(6);
    let ctx = Dialog {
        session: Some(6),
        ..Default::default()
    };
    let d = col(&c.dialog("anything", &cands, &ctx), "session_decay");
    // Sitzungen 1, 1, 3, 3, 6, 9: gleich 6 -> 1, naeher -> groesser, weiter weg -> kleiner
    assert_eq!(d[4], 1.0);
    assert!(d[2] > d[0] && d[2] == d[3] && d[0] == d[1], "{d:?}");
    assert!(
        (d[2] - (-3.0f32 / 3.0).exp()).abs() < 1e-6 && (d[5] - (-3.0f32 / 3.0).exp()).abs() < 1e-6,
        "{d:?}"
    );
    // Ohne Angabe zaehlt die Sitzung des besten Kandidaten.
    let d = col(&c.dialog("anything", &cands, &Dialog::default()), "session_decay");
    assert_eq!((d[0], d[1]), (1.0, 1.0));
    assert!(d[4] < d[2] && d[5] < d[4], "{d:?}");
    // tau = 0: nur dieselbe Sitzung.
    let only = Dialog {
        tau: 0.0,
        ..Default::default()
    };
    assert_eq!(
        col(&c.dialog("x", &cands, &only), "session_decay"),
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    );
}

#[test]
fn speaker_match_follows_the_named_speaker_then_the_best_hit() {
    let c = world(&CHAT);
    let cands = pool(6);
    // Die Frage nennt Melanie: ihre Zuege 1, die von Caroline 0, der ohne Sprecher 0,5.
    let m = col(
        &c.dialog("What did Melanie paint", &cands, &Dialog::default()),
        "speaker_match",
    );
    assert_eq!(m, [1.0, 0.0, 0.0, 0.0, 1.0, 0.5]);
    // Eine Angabe von aussen schlaegt die Frage.
    let ctx = Dialog {
        speaker: Some("Caroline"),
        ..Default::default()
    };
    let m = col(&c.dialog("What did Melanie paint", &cands, &ctx), "speaker_match");
    assert_eq!(m, [0.0, 1.0, 1.0, 1.0, 0.0, 0.5]);
    // Nennt die Frage keinen Sprecher, gilt der des besten Kandidaten.
    let m = col(&c.dialog("sunrise lake", &cands, &Dialog::default()), "speaker_match");
    assert_eq!(m, [1.0, 0.0, 0.0, 0.0, 1.0, 0.5]);
    // Ein Name, den der Korpus nie sah, belegt nichts: alles bleibt neutral.
    let ctx = Dialog {
        speaker: Some("Zacharias"),
        ..Default::default()
    };
    assert!(col(&c.dialog("x", &cands, &ctx), "speaker_match")
        .iter()
        .all(|&v| v == 0.5));
}

#[test]
fn entity_overlap_counts_text_speaker_and_the_neighbour_turn() {
    let c = world(&CHAT);
    let cands = pool(6);
    let e = col(
        &c.dialog("When did Melanie visit Paris", &cands, &Dialog::default()),
        "entity_overlap",
    );
    // "melanie" und "paris" stehen je in einem Zug: gleiches IDF, jede Haelfte ist 0,5 wert.
    //   0: Melanie spricht (0,5)           1: Nachbar 0 hat Melanie als Sprecherin (0,25)
    //   2: Paris im Text, Nachbar 3 nennt Melanie (0,5 + 0,25)    3: Melanie im Text, Nachbar 2 nennt Paris (0,75)
    //   4: Melanie spricht (0,5)           5: eigene Sitzung, ohne Namen (0)
    let want = [0.5, 0.25, 0.75, 0.75, 0.5, 0.0];
    assert!(e.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6), "{e:?}");
    let both = world(&[("Melanie went to Paris", 1, None)]);
    assert_eq!(
        both.dialog("did Melanie go to Paris", &pool(1), &Dialog::default())[at("entity_overlap")],
        1.0
    );
    // Ohne Eigennamen in der Frage: 0, nicht NaN.
    assert!(
        col(&c.dialog("what happened", &cands, &Dialog::default()), "entity_overlap")
            .iter()
            .all(|&v| v == 0.0)
    );
}

/// Die neuen Signale beruehren nichts Bestehendes.
#[test]
fn existing_blocks_are_unchanged() {
    assert_eq!((N_FEATURES, N_FUSION, N_DENSE, N_DIALOG), (32, 5, 10, 3));
    let c = world(&CHAT);
    let cands = pool(6);
    let (mut a, mut b) = (vec![], vec![]);
    c.features("When did Melanie visit Paris", &cands, &mut Scratch::default(), &mut a);
    let _ = c.dialog("When did Melanie visit Paris", &cands, &Dialog::default());
    c.features("When did Melanie visit Paris", &cands, &mut Scratch::default(), &mut b);
    assert_eq!(a, b, "dialog() veraendert den Korpus nicht");
    let f1 = c
        .fusion("When did Melanie visit Paris", &cands, &mut FusionScratch::default())
        .unwrap();
    assert_eq!(f1.len(), cands.len() * N_FUSION);
}

#[test]
fn hostile_inputs_stay_finite_and_in_range() {
    let c = world(&CHAT);
    assert!(c.dialog("x", &[], &Dialog::default()).is_empty());
    let cands = pool(6);
    let long = "Melanie ".repeat(5000);
    let wild = Dialog {
        session: Some(u32::MAX),
        speaker: Some(""),
        tau: f32::NAN,
    };
    for q in ["", "?!", &long, "Paris Paris Paris", "Zacharias Quentin"] {
        for ctx in [Dialog::default(), wild] {
            let v = c.dialog(q, &cands, &ctx);
            assert_eq!(v.len(), 6 * N_DIALOG);
            assert!(
                v.iter().all(|x| x.is_finite() && (0.0..=1.0).contains(x)),
                "{q:?} {ctx:?}: {v:?}"
            );
        }
    }
    let empty = Corpus::new();
    assert!(empty.dialog("x", &[], &Dialog::default()).is_empty());
}

/// Unter 0,2 ms je Pool (50 Kandidaten, 20 Fragewoerter) im Release-Bau; im Debug-Bau (ohne Optimierung)
/// gilt eine grobe Obergrenze. Gemessener Wert steht im PR.
#[test]
fn dialog_signals_cost_well_under_two_tenths_of_a_millisecond() {
    let mut c = Corpus::new();
    for i in 0..400u32 {
        let who = ["Anna", "Ben", "Carla", "Dev"][(i % 4) as usize];
        c.push(
            &format!(
                "{who} talked about plan {} with Marta and Piotr at the harbour office",
                i % 37
            ),
            UnitMeta {
                session: i / 8,
                speaker: Some(who),
                ..Default::default()
            },
        );
    }
    let cands: Vec<Candidate> = (0..50)
        .map(|i| Candidate {
            unit: i * 7,
            base: 50.0 - i as f32,
        })
        .collect();
    let q = "When did Anna and Marta discuss the plan for the harbour office with Piotr and Dev last spring or summer";
    let ctx = Dialog::default();
    let _ = c.dialog(q, &cands, &ctx);
    let runs = 300;
    let t = Instant::now();
    let mut keep = 0.0;
    for _ in 0..runs {
        keep += c.dialog(q, &cands, &ctx)[0];
    }
    let ms = t.elapsed().as_secs_f64() * 1e3 / runs as f64;
    assert!(keep.is_finite());
    println!("dialog(): {ms:.4} ms je Pool (50 Kandidaten)");
    let limit = if cfg!(debug_assertions) { 5.0 } else { 0.2 };
    assert!(ms < limit, "{ms} ms >= {limit} ms");
}
